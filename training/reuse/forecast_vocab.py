"""Choose a fixed-capacity shortlist vocabulary from the first full draft."""
from __future__ import annotations

import torch

CORE = (8192, 32768)
RESERVE = 1024
CONTEXT = 512
RULES = ("fixed", "first", "prompt", "forecast", "combined")


def validate(order, vocab, sizes, reserve, context):
    if (not sizes or len(sizes) != len(set(sizes)) or not 0 < context <= reserve
            or not 0 < reserve < min(sizes) or not 16 <= min(sizes) <= max(sizes) <= len(order)
            or order.dtype != torch.long or order.ndim != 1 or order.unique().numel() != order.numel()
            or not 0 <= order.min() <= order.max() < vocab):
        raise ValueError("Invalid frequency order, capacity or fixed reservation")


def ranking(logits):
    """Largest base log probability over the first draft's predicted positions."""
    if logits.ndim != 2 or not len(logits) or not torch.is_floating_point(logits):
        raise ValueError("Expected draft positions by global token ID")
    return logits.float().log_softmax(-1).amax(0)


def fill(table, prefix, core, capacity, context):
    """Prefer the confirmed prefix. Break ties after that by global token ID."""
    value = table.clone()
    if prefix is not None:
        value.index_fill_(0, prefix[-context:], torch.inf)
    value.index_fill_(0, core, -torch.inf)
    # Sort by score, then ID. The second sort puts weight rows in global
    # token order so that shortlist ties have the same meaning across lists.
    extend = value.argsort(descending=True, stable=True)[:capacity-len(core)]
    return torch.cat([core, extend]).sort().values


def choose(order, prefix, logits, *, sizes=CORE, reserve=RESERVE, context=CONTEXT):
    """The only input tokens are the prompt and the first confirmed anchor."""
    scores = ranking(logits)
    vocab = len(scores)
    validate(order, vocab, sizes, reserve, context)
    if (prefix.ndim != 1 or prefix.dtype != torch.long or len(prefix) < 2
            or prefix.min() < 0 or prefix.max() >= vocab or not torch.isfinite(scores).all()
            or prefix.device != order.device or scores.device != order.device):
        raise ValueError("Invalid confirmed prefix, device or draft scores")
    freq = torch.full_like(scores, -torch.inf)
    freq[order] = -torch.arange(len(order), device=order.device, dtype=freq.dtype)
    out = {}
    for k in sizes:
        core = order[:k-reserve]
        out["fixed", k] = out["first", k] = order[:k].sort().values
        out["prompt", k] = fill(freq, prefix, core, k, context)
        out["forecast", k] = fill(scores, None, core, k, context)
        out["combined", k] = fill(scores, prefix, core, k, context)
    if any(len(ids) != k or not (ids[1:] > ids[:-1]).all() for (_, k), ids in out.items()):
        raise ValueError("Duplicate or missing output rows")
    return out
