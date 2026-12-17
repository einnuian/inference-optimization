"""A low-rank token transition controlled by each parallel draft position."""
from __future__ import annotations

from torch import nn

from .compact import Compact, Config, Transition, linear, rms

RULES = ("context", "token")


class Gated(Compact):
    """Modulate the preceding token's code before the shared vocabulary projection."""

    def __init__(self, rule, c=Config()):
        super().__init__(c)
        if rule not in RULES:
            raise ValueError("Expected context or token gate")
        self.rule = rule
        self.modulate = linear(c.target, c.rank)
        # Both models begin with the same transition as Compact.
        nn.init.zeros_(self.modulate.weight)

    def scale(self, signal):
        return 1 + self.modulate(rms(signal)).tanh()

    def codes(self, previous, scale):
        if self.rule == "token":
            if scale is not None:
                raise ValueError("Token control must use only the preceding token")
            scale = self.scale(previous)
        elif scale is None:
            raise ValueError("Each prediction needs an activation from its own slot")
        return rms(self.bias_in(rms(previous))) * scale

    def correction(self, preceding):
        raise ValueError("Bind the predicted block before scoring a gated transition")

    def correction_for(self, preceding, prediction):
        if preceding.shape != prediction.shape:
            raise ValueError("Expected one known predecessor per training position")
        scale = self.scale(prediction) if self.rule == "context" else None
        return self.bias_out(self.codes(preceding, scale))

    def transition(self, embed, prediction):
        return SlotTransition(self, embed, prediction)


class SlotTransition(Transition):
    """Keep only the predicted scale. Each branch supplies its own predecessor."""

    def __init__(self, model, embed, prediction):
        super().__init__(model, embed)
        if prediction.ndim != 3 or prediction.shape[1:] != (model.c.slots, model.c.target):
            raise ValueError("Bind a complete predicted block")
        self.batch = prediction.size(0)
        self.scale = model.scale(prediction) if model.rule == "context" else None

    def bias_at_slot(self, previous, slot):
        if previous.shape != (self.batch,) or not 0 <= slot < self.model.c.slots:
            raise ValueError("Missing predecessor or invalid position")
        scale = self.scale[:, slot] if self.scale is not None else None
        return self.model.bias_out(self.model.codes(self.embed(previous), scale))

    def compute_step_bias(self, previous, hidden):
        # Used once for all provisional predecessors or a truncated teacher trace.
        if (hidden is not None or previous.ndim != 1 or previous.numel() % self.batch
                or not 1 <= previous.numel()//self.batch <= self.model.c.slots):
            raise ValueError("Expected a flat batch of complete or truncated prefixes")
        steps = previous.numel()//self.batch
        scale = None if self.scale is None else self.scale[:, :steps].flatten(0, 1)
        return self.model.bias_out(self.model.codes(self.embed(previous), scale))

    def factors(self, previous):
        if previous.ndim != 3 or previous.shape[:2] != (self.batch, self.model.c.slots):
            raise ValueError("Expected a predecessor table for each slot")
        scale = None if self.scale is None else self.scale.unsqueeze(2)
        return self.model.codes(self.embed(previous), scale), self.model.bias_out.weight
