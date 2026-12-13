"""Fold Compact's vocabulary projection while preserving its learned RMS scale.

The matrix product follows NarrowSpec (Valliappan et al., arXiv:2611.23835,
section 2.3). Here RMS normalization sits between the two matrices. Its scalar
depends on the input slot and must still be evaluated before adding any
predecessor-dependent scores.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .compact import Compact


class Projection:
    """Store W diag(gamma) P once for a supported frozen base projection."""

    @staticmethod
    def supports(model):
        return type(model) is Compact

    @torch.no_grad()
    def __init__(self, model, head, *, chunk=4096):
        if (not self.supports(model) or model.training or head.training or
                any(p.requires_grad for p in model.parameters()) or head.weight.requires_grad):
            raise ValueError("Use a frozen Compact model and output matrix")
        W, P, gamma = head.weight, model.project.weight, model.final.weight
        c = model.c
        if (head.bias is not None or model.project.bias is not None
                or W.shape != (c.vocab, c.target) or P.shape != (c.target, c.width)
                or gamma.shape != (c.target,) or model.final.eps is None
                or not W.device == P.device == gamma.device or not W.dtype == P.dtype == gamma.dtype
                or W.dtype not in (torch.bfloat16, torch.float32, torch.float64)
                or type(chunk) is not int or chunk < 1):
            raise ValueError("Invalid head, precision or chunk size")
        if W.is_cuda and torch.backends.cuda.matmul.allow_tf32:
            raise ValueError("Disable TF32 for the one-time matrix product")
        self.model = model
        # Bound the temporary space for the 151,936 by 4,096 readout. Retain
        # the product in the same precision used by the unmodified decoder.
        acc = torch.float64 if W.dtype == torch.float64 else torch.float32
        projection = gamma.to(acc)[:, None] * P.to(acc)
        self.weight = W.new_empty((c.vocab, c.width))
        for part, block in zip(self.weight.split(chunk), W.split(chunk), strict=True):
            part.copy_(block.to(acc) @ projection)
        if not torch.isfinite(self.weight).all():
            raise ValueError("Nonfinite folded weights")

    @property
    def nbytes(self):
        return self.weight.numel() * self.weight.element_size()


class Folded(Projection):
    """Inference-only readout for the original, unmodified Compact architecture."""

    def __call__(self, slots):
        # The denominator is shared by vocabulary entries within each slot.
        # It scales only the base scores. Transition logits are added later.
        y = self.model.project(slots)
        acc = torch.float64 if y.dtype == torch.float64 else torch.float32
        norm = torch.rsqrt(y.to(acc).square().mean(-1, keepdim=True) + self.model.final.eps)
        return (F.linear(slots, self.weight).to(acc) * norm).to(y.dtype)

    def inputs(self, memory, lengths, embeddings):
        slots, _, _, _ = self.model.mix(memory, lengths, embeddings)
        return self(slots)
