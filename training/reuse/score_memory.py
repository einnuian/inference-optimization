"""Train Compact to read earlier Qwen predictions without a second large head.

The three models share parameter names, shapes and initialization. The first
preserves the learned history read. The second moves its channel gain to the
base prediction only. The third uses Qwen's last normalized state for the
value. Its projection already exists in the verifier's output scores.
"""
from __future__ import annotations

import torch

from .compact import Config, rms
from .continuation import Continuation, weights


ARMS = ("original", "separate", "scores")


def inverse_rms(x, eps=1e-6):
    z = x.double() if x.dtype == torch.float64 else x.float()
    return torch.rsqrt(z.square().mean(-1, keepdim=True)+eps)


class ScoreMemory(Continuation):
    """Keep the three ordinary feature taps. Change only the history value."""

    def __init__(self, arm, c=Config()):
        super().__init__("same-row", c)
        if arm not in ARMS:
            raise ValueError("Unregistered retrieval arm")
        self.arm = arm

    def memory(self, features):
        if len(features) != len(self.c.taps)+1 or features[-1].shape != features[-2].shape:
            raise ValueError("The final state must align with every intermediate feature")
        if self.arm != "scores":
            return super().memory(features[:-1])
        from .compact import Compact
        compressed = Compact.memory(self, features[:-1])
        return torch.cat((compressed, rms(features[-1])), dim=-1)

    def components(self, memory, anchors, embeddings):
        compressed, late = memory.split([self.c.width, self.c.target], -1)
        x, bank, valid, idx = self.mix(compressed, anchors, embeddings)
        q = rms(self.query(x))
        k = rms(self.key(rms(bank)))
        a = weights(q @ k.transpose(1, 2) * (self.c.rank ** -0.5), valid, "same-row")
        values = late[idx.clamp_min(0)].masked_fill(~valid[..., None], 0)
        return x, self.project(x), self.gate(x).tanh(), a, a @ values

    def forward(self, memory, anchors, embeddings):
        if self.arm == "original":
            return super().forward(memory, anchors, embeddings)
        _, base, gate, _, history = self.components(memory, anchors, embeddings)
        added = gate * history
        mixed = base + added
        # Keep the original RMS denominator. Remove the learned channel
        # gain from the history part of the numerator only. This correction
        # is exactly zero for a newly initialized model.
        result = self.final(mixed)
        correction = (1.-self.final.weight) * (added * inverse_rms(mixed, self.final.eps))
        return result + correction.to(result.dtype)
