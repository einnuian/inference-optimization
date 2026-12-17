"""Reuse scores for verified positions with a circular, fixed-address history."""
from __future__ import annotations

from copy import copy

import torch
from torch.nn import functional as F

from .folded import Projection
from .score_memory import ScoreMemory, inverse_rms


class CachedScores(Projection):
    """Store the last W raw Qwen projections and one normalization factor per row.

    The score buffer never shifts. The small matrix of attention weights maps
    chronological positions to physical slots before multiplying by the buffer.
    """

    @staticmethod
    def supports(model):
        return type(model) is ScoreMemory and model.arm == "scores"

    @torch.no_grad()
    def __init__(self, model, head, *, chunk=4096):
        super().__init__(model, head, chunk=chunk)
        self.head = head
        self._allocate()

    def new_history(self, model, head):
        """Share only the immutable folded product across chain and tree policies."""
        if model is not self.model or head is not self.head:
            raise ValueError("Mismatched projection or model")
        other = copy(self)
        other._allocate()
        return other

    def _allocate(self):
        c = self.model.c
        self.scores = self.weight.new_zeros((c.window, c.vocab))
        acc = torch.float64 if self.weight.dtype == torch.float64 else torch.float32
        self.inv = self.weight.new_zeros(c.window, dtype=acc)
        self.rows = torch.arange(c.window, device=self.weight.device)
        self.order = self.rows.clone()
        self.end = 0

    @property
    def cache_bytes(self):
        return sum(t.numel()*t.element_size() for t in
                   (self.scores, self.inv, self.rows, self.order))

    @torch.no_grad()
    def start(self, final):
        """Charge one projection of the retained prompt states per request."""
        if not 1 <= len(final) <= self.model.c.window:
            raise ValueError("Require the retained prompt window")
        self.end = 0
        self.scores.zero_()
        self.inv.zero_()
        self.append(final, self.head(final))

    @torch.no_grad()
    def append(self, final, logits):
        """Consume exactly the accepted verifier rows, in sequence order."""
        c, n = self.model.c, len(final)
        if (not 1 <= n <= c.window or final.shape != (n, c.target)
                or logits.shape != (n, c.vocab)
                or final.dtype != self.weight.dtype or logits.dtype != self.weight.dtype
                or final.device != self.weight.device or logits.device != self.weight.device):
            raise ValueError("Expected aligned final states and raw Qwen logits")
        pos = (self.rows[:n] + self.end) % c.window
        self.scores.index_copy_(0, pos, logits)
        self.inv.index_copy_(0, pos, inverse_rms(final).squeeze(-1))
        self.end = (self.end+n) % c.window
        self.order.copy_((self.rows-self.end) % c.window)

    def inputs(self, memory, lengths, embeddings):
        """Combine the narrow base projection and raw score mixture before transitions."""
        if lengths.shape != (1,) or not 1 <= len(memory) <= self.model.c.window:
            raise ValueError("Expected one bounded history")
        x, base, gate, mass, value = self.model.components(memory, lengths, embeddings)
        scale = inverse_rms(base + gate*value, self.model.final.eps)
        # Keep the large, fixed matrices in the target's storage precision.
        attention = mass[0].index_select(-1, self.order)
        projected = F.linear(x[0], self.weight)
        coeff = (attention * self.inv * gate[0]).to(projected.dtype)
        mixed = torch.addmm(projected, coeff, self.scores)
        return (mixed[None] * scale).to(projected.dtype)
