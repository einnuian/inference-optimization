"""Freeze the DSpine output matrix once per answer and reuse the packed rows."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .forecast_vocab import CONTEXT, RESERVE, RULES, ranking, validate
from .narrow import ranked_columns


class PackedHead:
    """Use a stationary core and write only the variable suffix of one dense matrix."""

    @torch.no_grad()
    def __init__(self, weight, order, capacity, rule, *, reserve=RESERVE, context=CONTEXT):
        if (rule not in RULES or weight.ndim != 2 or not torch.is_floating_point(weight)
                or weight.device != order.device or weight.requires_grad):
            raise ValueError("Use a frozen output matrix and the colocated training order")
        validate(order, len(weight), [capacity], reserve, context)
        self.weight, self.rule = weight, rule
        self.reserve, self.context = reserve, context
        self.cut = capacity-reserve
        # Core rows stay in frequency order. Resolve all ties by global token ID.
        self.ids = order[:capacity].clone()
        self.packed = weight.index_select(0, self.ids)
        self.prior = None
        if rule == "prompt":
            self.prior = torch.full((len(weight),), -torch.inf, dtype=torch.float32, device=weight.device)
            self.prior[order] = -torch.arange(len(order), dtype=torch.float32, device=weight.device)
        self.reset()

    def reset(self):
        self.ready = self.rule == "fixed"

    @torch.no_grad()
    def freeze(self, scores, prefix):
        """Read through the anchor. The next proposal cannot modify this request's list."""
        if self.ready:
            raise ValueError("The output list is already frozen")
        if (scores.ndim != 2 or scores.shape[-1] != len(self.weight) or not len(scores)
                or scores.device != self.ids.device or prefix.device != self.ids.device
                or prefix.ndim != 1 or len(prefix) < 2 or prefix.dtype != torch.long):
            raise ValueError("Missing full draft scores or committed prefix")
        if self.rule != "first":
            score = self.prior.clone() if self.prior is not None else ranking(scores)
            if self.rule in ("combined", "prompt"):
                score.index_fill_(0, prefix[-self.context:], torch.inf)
            score.index_fill_(0, self.ids[:self.cut], -torch.inf)
            # Stable order makes ID the secondary key. Copy only the tail into
            # buffers owned by the captured graph. No index readback is needed.
            tail = self.ids[self.cut:]
            tail.copy_(score.argsort(descending=True, stable=True)[:self.reserve])
            torch.index_select(self.weight, 0, tail, out=self.packed[self.cut:])
        self.ready = True

    def project(self, hidden):
        """Fixed-shape projection for CUDA replay. The caller checks readiness on dispatch."""
        return F.linear(hidden, self.packed)

    def shortlist(self, hidden):
        scores = self.project(hidden)
        return self.ids[ranked_columns(scores, self.ids)].sort(-1).values
