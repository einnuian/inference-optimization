"""Retrieve the continuation of an earlier matching prefix from committed Qwen states."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .compact import Compact, Config, linear, rms

RULES = ("aligned", "same-row")
VARIANTS = (*RULES, "adapter")
DENSE_GPUS = ("A6000", "L40", "L40S", "H100", "H100-PCIe")
DENSE_POOL = "A6000|l40|l40s|h100"


def weights(scores, valid, rule):
    """Return attention weights in value order.

    For slot j, a historical prefix at p supplies the state at p+j+1.
    The control uses the state at p+j+1 for both the key and the value.
    Each slot gets the same eligible value rows under both rules.
    """
    batch, slots, window = scores.shape
    if rule not in RULES or valid.shape != (batch, window):
        raise ValueError("Invalid alignment or prefix mask")
    rows = torch.arange(window, device=scores.device)[None, :]
    prev = rows - 1 - torch.arange(slots, device=scores.device)[:, None]
    position = prev.clamp_min(0).expand(batch, -1, -1)
    allowed = (prev >= 0) & valid[:, None, :] & valid[:, None, :].expand_as(scores).gather(2, position)
    if rule == "aligned":
        scores = scores.gather(2, position)
    # A short history can leave a slot with no eligible values. Give it zero mass.
    z = scores.float().masked_fill(~allowed, torch.finfo(torch.float32).min)
    return z.softmax(-1).masked_fill(~allowed, 0).to(scores.dtype)


class Continuation(Compact):
    """Compare a gated history read with a gated update to the current query."""

    def __init__(self, rule, c=Config()):
        super().__init__(c)
        if rule not in VARIANTS:
            raise ValueError(rule)
        self.rule = rule
        self.query = linear(c.width, c.rank)
        self.key = linear(c.width, c.rank)
        self.gate = linear(c.width, 1)
        nn.init.zeros_(self.gate.weight)

    def memory(self, features):
        if self.rule == "adapter":
            return super().memory(features)
        # Keep the same row index convention in training, graph replay and selection.
        return torch.cat([super().memory(features), rms(features[-1])], -1)

    def forward(self, memory, anchors, embeddings):
        if self.rule == "adapter":
            # Reuse exactly the two rank-128 matrices and the scalar gate.
            # Only the current query enters this extra path. The original
            # mixer has the same access to the compressed history in both arms.
            x, _, _, _ = self.mix(memory, anchors, embeddings)
            z = F.linear(F.silu(self.query(x)), self.key.weight.t())
            update = rms(self.project(z))
            return self.final(self.project(x) + self.gate(x).tanh() * update)
        compressed, late = memory.split([self.c.width, self.c.target], -1)
        x, bank, valid, indexes = self.mix(compressed, anchors, embeddings)
        q = rms(self.query(x))
        k = rms(self.key(rms(bank)))
        scores = q @ k.transpose(1, 2) * (self.c.rank ** -0.5)
        attn = weights(scores, valid, self.rule)
        values = late[indexes.clamp_min(0)].masked_fill(~valid[..., None], 0)
        retrieved = attn @ values
        return self.final(self.project(x) + self.gate(x).tanh() * retrieved)


def matched_starts(cap, history, device):
    """Use 512 starts only for the fixed retrieval and equal-parameter controls."""
    if cap == 512:
        return history in ("same-row", "adapter") and device in ("cpu", DENSE_POOL, *DENSE_GPUS)
    return cap == 64 and device not in ("H100", "H100-PCIe", DENSE_POOL)


def validate(args):
    from .gated import RULES as GATES
    history = getattr(args, "continuation", None)
    gate = getattr(args, "gate", None)
    allowed = (history in VARIANTS and gate is None) or (gate in GATES and history is None)
    limits = {"cpu": 256, **dict.fromkeys(DENSE_GPUS, 2304)}
    if (not allowed or args.mode != "prefix" or args.sampler != "matched"
            or not matched_starts(args.anchors, history, args.gpu) or args.chunk != 64 or not args.features
            or args.gpu not in limits or args.limit != limits[args.gpu]
            or getattr(args, "turns_per_update", 8) != 8
            or any(getattr(args, key, None) is not None for key in
                   ("capacity", "capacity_replay", "revisit", "pause_after"))
            or getattr(args, "dspark_recipe", False)):
        raise ValueError("Use one architecture change and a registered matched prefix schedule")


def restore(spec, progress):
    from .revisit import ORIGINAL
    from .selection import FEATURES
    from .spacing import verify_exposure
    if (spec["mode"] != "prefix" or spec["order"] != ORIGINAL
            or not matched_starts(spec["anchors"], spec.get("continuation"), spec["gpu"])
            or spec["seed"] != 42 or spec["batch"] != 8 or spec["chunk"] != 64
            or spec["steps"] != 2304 or spec["selection"] != FEATURES or spec["sampler"] != "matched"
            or (spec["gpu"], spec["limit"]) not in (
                ("cpu", 256), ("A6000|l40|l40s", 2304), (DENSE_POOL, 2304))
            or {"intervention", "capacity", "revisit", "update_by", "transfer"} & spec.keys()
            or len({"continuation", "gate"} & spec.keys()) != 1):
        raise ValueError("Changed the matched architecture experiment")
    if spec["anchors"] == 512:
        if progress is None:
            raise ValueError("Provide the completed dense training record")
        if spec["gpu"] == "cpu":
            from .initialization import check_counts
            check_counts(512, progress)
        else:
            from .train import check_prefix_counts
            check_prefix_counts(progress)
    elif progress is not None:
        verify_exposure(progress)
        if progress["step"] != spec["limit"]:
            raise ValueError("Expected the fixed training exposure")
    if "gate" in spec:
        from .gated import Gated
        return Gated(spec["gate"])
    if spec["continuation"] not in VARIANTS:
        raise ValueError("Unknown retrieval or capacity control")
    return Continuation(spec["continuation"])
