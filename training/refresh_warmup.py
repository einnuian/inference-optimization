"""Teacher-forced refresh distillation over multiple causal views of a clean turn."""
from collections import Counter
import random
import torch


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


def distill_turn(model, teacher, row, *, seed, cursor, anchors, temperature, eos, stop, autocast_dtype=None, max_new_tokens=32):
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
    cuts = sample_cuts(len(answer), anchors, seed, cursor)
    work = Counter(turn_exposures=1, input_tokens=len(all_ids), assistant_input_tokens=len(answer),
                   teacher_backbone_calls=1, teacher_token_rows=len(all_ids))
    numerator = 0.
    by_anchor = []
    for cut in cuts:
        if stop[0]:
            return None
        anchor = len(prefix) + cut - 1
        forced = answer[cut:cut + min(model.c.active, max_new_tokens)]
        for j, token in enumerate(forced):
            if token in eos:
                forced = forced[:j + 1]
                break
        width = len(forced)
        view = turn.view(anchor)
        with precision():
            bank, _ = model(view, all_ids[anchor], anchor, 0)
            q = model.head.forced_logits(bank[:width], all_ids[anchor], forced)
            with torch.no_grad():
                logp = (turn.target_logits(anchor, width) / temperature).log_softmax(-1)
                prob = logp.exp()
            loss = (prob * (logp - q.float().log_softmax(-1))).sum()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite teacher-forced KL for {row['id']} at cut {cut}")
        loss.backward()
        numerator += float(loss.detach())
        by_anchor.append({"cut": cut, "supervised_rows": width})
        work.update(anchors=1, refresh_rounds=1, state_queries=len(bank),
                    teacher_logit_rows=width, base_draft_logit_rows=0 if model.c.full_head else width,
                    supervised_prediction_rows=width,
                    full_correction_vocab_rows=width if model.c.full_head else 0,
                    shortlist_correction_rows=0 if model.c.full_head else width)
        del loss, q, prob, logp, bank
    return numerator, work, by_anchor
