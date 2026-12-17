"""Teacher-forced refresh distillation over multiple causal views of a clean turn."""
from collections import Counter
import random
import torch
from .reserve_b import History


def sample_cuts(length, cap, seed, cursor):
    if min(length, cap) < 1:
        raise ValueError("A positive anchor cap and nonempty assistant response are required")
    rng = random.Random(f"{seed}/{cursor}/anchor")
    first = rng.randrange(length)
    # Preserve the existing one-anchor draw and nest larger caps as prefixes.
    if cap == 1:
        return [first]
    rest = list(range(length))
    rest.pop(first)
    rng.shuffle(rest)
    return [first] + rest[:cap - 1]


class CleanTurn:
    """Keep one immutable clean cache per turn. Each view exposes only earlier KV."""
    @torch.no_grad()
    def __init__(self, teacher, ids):
        self.teacher = teacher
        if teacher.cache is not None or teacher.pending:
            raise RuntimeError("The branch teacher must be idle before clean-turn extraction")
        # The native Qwen adapter captures the exact final-tap outputs and the
        # backbone's final normalized hidden states in one causal prefill.
        try:
            self.final, self.features = teacher._forward(ids, prefill=False)
            self.cache = teacher.cache
        finally:
            teacher.finish()

    def view(self, anchor):
        if not 0 <= anchor < len(self.final):
            raise ValueError("Anchor exceeds clean turn")
        return PrefixView(self, anchor)

    @torch.no_grad()
    def target_logits(self, anchor, width):
        return self.teacher.target.get_output_embeddings()(self.final[anchor:anchor + width]).float()


class PrefixView:
    def __init__(self, turn, anchor):
        self.turn, self.anchor = turn, anchor
        self.last_clean = turn.features[:, anchor - 1] if anchor else None
        self.rotary = turn.teacher.rotary

    def embed(self, ids):
        return self.turn.teacher.embed(ids)

    def native(self, layer, window):
        if self.anchor == 0:
            return None
        cache = self.turn.cache
        if hasattr(cache, "layers"):
            entry = cache.layers[layer]
            keys, values = entry.keys, entry.values
        else:
            keys, values = cache[layer]
        start = max(0, self.anchor - window) if window is not None else 0
        return keys[:, :, start:self.anchor], values[:, :, start:self.anchor]


def clean_windows(row, active, *, seed, cursor, anchors, eos, max_new_tokens):
    answer = row["completion_ids"]
    windows = []
    for cut in sample_cuts(len(answer), anchors, seed, cursor):
        forced = answer[cut:cut + min(active, max_new_tokens)]
        width = next((j + 1 for j, token in enumerate(forced) if token in eos), len(forced))
        windows.append((cut, forced[:width]))
    return windows


def distill_turn(model, teacher, row, *, seed, cursor, anchors, temperature, eos, stop,
                 autocast_dtype=None, max_new_tokens=32, head_only=False, windows=None, gradient_scale=1.):
    """Accumulate summed KL gradients one anchor at a time to bound live activations."""
    if max_new_tokens < 1 or temperature <= 0:
        raise ValueError("The warmup output cap and teacher temperature must be positive")
    prefix, answer = row["prompt_ids"], row["completion_ids"]
    all_ids = prefix + answer
    device = teacher.device
    ids = torch.tensor(all_ids, device=device)
    def precision():
        return torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None)

    if stop[0]:
        return None
    with precision():
        turn = CleanTurn(teacher, ids)
    if windows is None:
        windows = clean_windows(row, model.c.active, seed=seed, cursor=cursor, anchors=anchors,
                                eos=eos, max_new_tokens=max_new_tokens)
    work = Counter(turn_exposures=1, input_tokens=len(all_ids), assistant_input_tokens=len(answer),
                   teacher_backbone_calls=1, teacher_token_rows=len(all_ids))
    numerator = 0.
    by_anchor = []
    for cut, forced in windows:
        if stop[0]:
            return None
        anchor = len(prefix) + cut - 1
        width = len(forced)
        first_scored = int(head_only)
        if width <= first_scored:
            by_anchor.append({"cut": cut, "supervised_rows": 0})
            continue
        view = turn.view(anchor)
        with precision():
            bank, _ = model(view, all_ids[anchor], anchor, 0)
            head_options = {"embed_tokens": view.embed} if model.c.prefix_residual != "none" else {}
            q = model.head.forced_logits(bank[:width], all_ids[anchor], forced, **head_options)
            with torch.no_grad():
                logp = (turn.target_logits(anchor, width) / temperature).log_softmax(-1)
                prob = logp.exp()
            loss = (prob[first_scored:] * (logp[first_scored:] - q[first_scored:].float().log_softmax(-1))).sum()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite teacher-forced KL for {row['id']} at cut {cut}")
        (loss * gradient_scale).backward()
        numerator += float(loss.detach())
        by_anchor.append({"cut": cut, "supervised_rows": width - first_scored})
        work.update(anchors=1, refresh_rounds=1, state_queries=len(bank),
                    teacher_logit_rows=width, base_draft_logit_rows=0 if model.c.full_head else width,
                    supervised_prediction_rows=width - first_scored,
                    full_correction_vocab_rows=width if model.c.full_head else 0,
                    prefix_residual_vocab_rows=max(width - 1, 0) if model.c.prefix_residual != "none" else 0,
                    shortlist_correction_rows=0 if model.c.full_head else width)
        del loss, q, prob, logp, bank
    return numerator, work, by_anchor


def promotion_example(row, config, seed, cursor, eos, max_new_tokens, *, sample=True):
    """Choose a legal jump into old reserve coordinates using a clean training turn."""
    rng = random.Random(f"{seed}/{cursor}/clean-promotion")
    if sample and rng.randrange(4):
        return None
    answer = row["completion_ids"]
    length = next((i + 1 for i, token in enumerate(answer) if token in eos), len(answer))
    displacement = config.active + rng.randrange(2)
    if displacement >= length:
        displacement = config.active
    if displacement >= length:
        return None
    cut = rng.randrange(length - displacement)
    width = min(config.active, max_new_tokens, length - cut - displacement)
    old_anchor = len(row["prompt_ids"]) + cut - 1
    return row["prompt_ids"] + answer[:length], old_anchor, displacement, width


def promotion_loss(model, teacher, example, temperature, *, turn=None):
    """Score clean successors after a deliberately advanced, causal bank transition."""
    tokens, old_anchor, displacement, width = example
    new_anchor = old_anchor + displacement
    ids = torch.tensor(tokens, device=teacher.device)
    if turn is None:
        turn = CleanTurn(teacher, ids)
    old_bank, old_positions = model(turn.view(old_anchor), tokens[old_anchor], old_anchor, 0)
    accepted = ids[old_anchor + 1:new_anchor]
    history = History(old_bank, old_positions, accepted, len(accepted), None)
    view = turn.view(new_anchor)
    bank, _ = model(view, tokens[new_anchor], new_anchor, 1, history)
    forced = tokens[new_anchor + 1:new_anchor + 1 + width]
    head_options = {"embed_tokens": view.embed} if model.c.prefix_residual != "none" else {}
    q = model.head.forced_logits(bank[:width], tokens[new_anchor], forced, **head_options).float()
    logp = (turn.target_logits(new_anchor, width) / temperature).log_softmax(-1)
    summed_kl = (logp.exp() * (logp - q.log_softmax(-1))).sum()
    return summed_kl, q.detach().argmax(-1).eq(logp.argmax(-1))
