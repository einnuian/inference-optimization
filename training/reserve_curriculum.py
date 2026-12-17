"""Train fresh and recurrent draft paths within one accumulated optimizer update."""
from collections import Counter
import math
import random

import torch

from .refresh_warmup import CleanTurn, clean_windows, distill_turn, promotion_example, promotion_loss
from .reserve_rollout import train_cycle


def assign_turns(cursors, stage, seed):
    """Balance the three training sources and the two authentic decode laws."""
    cursors = list(cursors)
    if not cursors or len(cursors) % 8 or len(set(cursors)) != len(cursors):
        raise ValueError("Supply unique turn cursors in a batch divisible by eight")
    if stage not in {"mixed_a", "mixed_b"}:
        raise ValueError("Unknown mixed curriculum stage")
    quarter = len(cursors) // 4
    authentic = quarter if stage == "mixed_a" else 2 * quarter
    sources = (["clean"] * (len(cursors) - authentic - quarter) + ["promotion"] * quarter
               + ["greedy", "stochastic"] * (authentic // 2))
    random.Random(f"{seed}/{cursors[0]}/{stage}/cohorts").shuffle(sources)
    return list(zip(cursors, sources))


@torch.no_grad()
def fixed_clean_metrics(model, teacher, row, *, seed, cursor, anchors, temperature, eos, max_new_tokens,
                        promotion=None):
    """Score fixed clean refresh windows and an optional promotion from one causal target pass.

    Each draft and target row receives the same reference predecessor. The caller controls
    autocast. The returned slot counts and sums can be pooled across differently sized turns.
    """
    if anchors < 1 or temperature <= 0 or max_new_tokens < 1:
        raise ValueError("Clean validation requires positive anchors, temperature and output cap")
    answer = row["completion_ids"]
    length = next((j + 1 for j, token in enumerate(answer) if token in eos), len(answer))
    answer = answer[:length]
    tokens = row["prompt_ids"] + answer
    if promotion is not None and promotion[0] != tokens:
        raise ValueError("Clean refresh and promotion validation must share the same teacher input")
    windows = clean_windows({"completion_ids": answer}, model.c.active, seed=seed, cursor=cursor,
                            anchors=anchors, eos=eos, max_new_tokens=max_new_tokens)
    turn = CleanTurn(teacher, torch.tensor(tokens, device=teacher.device))
    totals = torch.zeros((min(max_new_tokens, model.c.active), 5), device=teacher.device)
    for cut, forced in windows:
        old_anchor = len(row["prompt_ids"]) + cut - 1
        view = turn.view(old_anchor)
        anchor = tokens[old_anchor]
        bank, _ = model(view, anchor, old_anchor, 0)
        options = {"embed_tokens": view.embed} if model.c.prefix_residual != "none" else {}
        width = len(forced)
        q = model.head.forced_logits(bank[:width], anchor, forced, **options).float()
        p = turn.target_logits(old_anchor, width).float()
        logp = (p / temperature).log_softmax(-1)
        kl = (logp.exp() * (logp - q.log_softmax(-1))).sum(-1)
        target_ids, draft_ids = p.argmax(-1), q.argmax(-1)
        previous = torch.tensor([anchor, *forced[:-1]], device=teacher.device)
        sums = totals[:width]
        sums[:, 0] += 1
        sums[:, 1] += draft_ids == target_ids
        sums[:, 2] += kl
        sums[:, 3] += draft_ids == previous
        sums[:, 4] += target_ids == previous
    by_slot = {}
    for slot, (count, matches, kl_sum, draft_repeats, target_repeats) in enumerate(totals.tolist(), 1):
        if not math.isfinite(kl_sum):
            raise FloatingPointError(f"Nonfinite fixed clean KL for {row['id']}, slot {slot}")
        if count:
            by_slot[slot] = {"count": int(count), "matches": int(matches), "kl_sum": kl_sum,
                             "draft_repeats": int(draft_repeats), "target_repeats": int(target_repeats)}
    extra = promotion_loss(model, teacher, promotion, temperature, turn=turn) if promotion is not None else None
    return by_slot, extra


def mixed_update(model, teacher, rows, cursors, *, stage, seed, eos, temperature, max_new_tokens,
                 stop, refresh_anchors=8, autocast_dtype=None):
    """Accumulate the weighted source means into initially empty model gradients.

    The caller clips and steps once. On interruption, it discards the partial gradients.
    Each turn releases its autograd graph before the next one starts.
    """
    assignments = assign_turns(cursors, stage, seed)
    weights = {"clean": .5, "promotion": .25, "authentic": .25}
    if stage == "mixed_b":
        weights.update(clean=.25, authentic=.5)
    eos = frozenset(eos)
    work, counts, totals, turns = Counter(), Counter(), Counter(), Counter()
    traces, clean, promotions = [], [], []
    fallbacks = 0

    def precision():
        return torch.autocast(teacher.device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None)

    # The authentic denominator depends on sampled EOS and actual block lengths.
    # Accumulate its summed KL first, then normalize its gradients once.
    for cursor, source in assignments:
        if stop[0]:
            return None
        if source in {"greedy", "stochastic"}:
            prompt, row_id, preceding = rows.anchor(cursor)
            cap = min(max_new_tokens, 8192 - len(prompt))
            if cap < 1:
                raise ValueError("An authentic prefix fills the training context window")
            rng = torch.Generator(device=teacher.device).manual_seed(seed + cursor)
            with precision():
                cycle = train_cycle(model, teacher, prompt, generator=rng, eos=eos, mode=source,
                                    phase="joint", max_new_tokens=cap, temperature=temperature,
                                    joint_loss="all_proposed")
            summed = cycle.loss * cycle.loss_rows
            if not torch.isfinite(summed):
                raise FloatingPointError(f"Nonfinite authentic KL at cursor {cursor}")
            summed.backward()
            totals["authentic"] += float(summed.detach())
            counts["authentic"] += cycle.loss_rows
            turns["authentic"] += 1
            work.update(cycle.work)
            work["assistant_input_tokens"] += preceding
            traces.append({"id": row_id, "cursor": cursor, "source": "authentic", "decode": source,
                           "preceding_assistant_tokens": preceding, "widths": cycle.widths,
                           "accepted": cycle.accepted, "reached": cycle.reached, "queries": cycle.queries,
                           "emitted": len(cycle.emitted), "work": cycle.work})
            del summed, cycle
            continue

        row = rows.row_for(cursor)
        if source == "promotion":
            example = promotion_example(row, model.c, seed, cursor, eos, max_new_tokens, sample=False)
            if example is not None:
                assistant_tokens = len(example[0]) - len(row["prompt_ids"])
                promotions.append((cursor, row["id"], example, assistant_tokens))
                counts["promotion"] += example[3]
                continue
            fallbacks += 1
        windows = clean_windows(row, model.c.active, seed=seed, cursor=cursor, anchors=refresh_anchors,
                                eos=eos, max_new_tokens=max_new_tokens)
        clean.append((cursor, row, windows))
        counts["clean"] += sum(len(forced) for _, forced in windows)

    if min(counts["clean"], counts["authentic"]) <= 0:
        raise ValueError("Each clean and authentic cohort must supply supervised positions")
    if not promotions:
        weights["clean"] += weights["promotion"]
        weights["promotion"] = 0.
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.mul_(weights["authentic"] / counts["authentic"])

    # Both remaining denominators are known from token IDs on the host.
    for cursor, row, windows in clean:
        if stop[0]:
            return None
        result = distill_turn(model, teacher, row, seed=seed, cursor=cursor, anchors=refresh_anchors,
                              temperature=temperature, eos=eos, stop=stop, autocast_dtype=autocast_dtype,
                              max_new_tokens=max_new_tokens, windows=windows,
                              gradient_scale=weights["clean"] / counts["clean"])
        if result is None:
            return None
        summed, measured, by_anchor = result
        if measured["supervised_prediction_rows"] != sum(len(forced) for _, forced in windows):
            raise RuntimeError("Measured clean row count differs from its gradient denominator")
        totals["clean"] += summed
        turns["clean"] += 1
        work.update(measured)
        traces.append({"id": row["id"], "cursor": cursor, "source": "clean",
                       "anchors": by_anchor, "work": dict(measured)})

    positions, jumps = Counter(), Counter()
    promotion_matches = 0
    for cursor, row_id, example, assistant_tokens in promotions:
        if stop[0]:
            return None
        tokens, _, displacement, width = example
        with precision():
            extra, matches = promotion_loss(model, teacher, example, temperature)
        if not torch.isfinite(extra):
            raise FloatingPointError(f"Nonfinite promotion KL at cursor {cursor}")
        (extra * (weights["promotion"] / counts["promotion"])).backward()
        totals["promotion"] += float(extra.detach())
        turns["promotion"] += 1
        promotion_matches += int(matches.sum())
        jumps[displacement] += 1
        always_refresh = model.c.mode == "always_refresh"
        if model.c.mode not in {"matched_fresh", "always_refresh"}:
            positions.update(range(displacement, min(displacement + width, model.c.states)))
        measured = Counter(turn_exposures=1, anchors=2, input_tokens=len(tokens),
                           assistant_input_tokens=assistant_tokens, refresh_rounds=1 + int(always_refresh),
                           update_rounds=int(not always_refresh),
                           state_queries=2 * (model.c.active if always_refresh else model.c.states),
                           teacher_backbone_calls=1, teacher_token_rows=len(tokens), teacher_logit_rows=width,
                           base_draft_logit_rows=0 if model.c.full_head else width,
                           full_correction_vocab_rows=width if model.c.full_head else 0,
                           shortlist_correction_rows=0 if model.c.full_head else width,
                           supervised_prediction_rows=width, clean_promotion_rows=width)
        if model.c.prefix_residual != "none":
            measured["prefix_residual_vocab_rows"] = max(width - 1, 0)
        work.update(measured)
        traces.append({"id": row_id, "cursor": cursor, "source": "promotion",
                       "displacement": displacement, "supervised_rows": width, "work": dict(measured)})
        del extra, matches

    if stop[0]:
        return None
    sources = {}
    objective = 0.
    for source, weight in weights.items():
        mean = totals[source] / counts[source] if counts[source] else None
        sources[source] = {"turns": turns[source], "rows": counts[source], "kl_sum": totals[source],
                           "mean_kl": mean, "weight": weight}
        if mean is not None:
            objective += weight * mean
    total_rows = sum(counts.values())
    if sum(turns.values()) != len(assignments) or total_rows != work["supervised_prediction_rows"]:
        raise RuntimeError("Mixed update counts differ from the measured turn or prediction totals")
    terms = {"sources": sources, "promotion_fallback_turns": fallbacks, "promotion_matches": promotion_matches,
             "promotion_displacements": dict(jumps), "promoted_old_positions_zero_based": dict(positions)}
    return objective, total_rows, work, sorted(traces, key=lambda row: row["cursor"]), terms
