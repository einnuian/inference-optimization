"""Expand all retained parents at once on a fixed transition table.

For a prefix-closed tree, every absent path starts with an absent child of
the root or a kept node. No descendant can outweigh that child. Comparing
the largest such child with the least likely retained node therefore tests
top-B optimality under the draft scores. This does not test target quality.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .fork import Packed


def pool(tree, edge):
    """Additive scores of the retained nodes and every one-edge extension."""
    n, d, k, _ = edge.shape
    batch = torch.arange(n, device=edge.device)
    parent = tree.parent
    lane = F.pad(tree.lane, (1, 0))
    depth = F.pad(tree.depth, (1, 0))
    prev = lane.gather(1, parent)
    step = edge[batch[:, None], tree.depth-1, prev, tree.lane]
    path = (step[:, None] * tree.visible).sum(-1)
    tail = edge[batch[:, None], depth.clamp_max(d-1), lane]
    children = F.pad(path, (1, 0))[:, :, None] + tail
    return path, children, depth, parent*k+tree.lane


@dataclass
class Certificate:
    mass: torch.Tensor
    omitted: torch.Tensor
    weakest: torch.Tensor
    upper: torch.Tensor

    def optimal(self, atol=1e-10):
        """Use log units to avoid confusing tiny probabilities with ties."""
        return self.omitted <= self.weakest + atol


def certificate(tree, logp):
    """Use double-precision, unrounded log probabilities for the offline check."""
    if (logp.dtype != torch.float64 or not torch.isfinite(logp).all() or (logp > 0).any()
            or (logp.logsumexp(-1).abs() > 1e-10).any()):
        raise ValueError("Expected finite normalized double-precision log probabilities")
    kept, next_scores, depth, old = pool(tree, logp)
    frontier = next_scores.masked_fill((depth >= logp.size(1))[:, :, None], -torch.inf)
    frontier = frontier.flatten(1).scatter(1, old, -torch.inf)
    omitted = frontier.amax(-1)
    # Each replacement in a better tree weighs at most exp(omitted).
    upper = (omitted.exp()[:, None]-kept.exp()).clamp_min(0).sum(-1)
    return Certificate(kept.exp().sum(-1), omitted, kept.amin(-1), upper)


def refine(tree, scores):
    """One fixed-size parallel expansion, selection and path remapping.

    Quantize negative log probabilities for this ranking only. Exact integer
    addition keeps equal-cost ancestors first in the stable order even when
    siblings rejoin. The independent certificate uses the original scores.
    """
    n, d, k, k2 = scores.shape
    r = tree.parent.size(1)
    if k < 2 or k != k2 or d < 1 or d > 1024 or tree.parent.shape != (n, r) or r < 1:
        raise ValueError("Incompatible transition table")
    costs = (-scores.float().log_softmax(-1) * (1 << 20)).round().clamp(0, 1 << 49).long()
    _, options, depth, old = pool(tree, costs)
    options = options.masked_fill((depth >= d)[:, :, None], torch.iinfo(costs.dtype).max)
    # The first axis indexes the old parent, including the anchor at 0.
    selected = options.flatten(1).argsort(dim=1, stable=True)[:, :r]
    parent = selected // k
    lane = selected % k
    ids = torch.arange(1, r+1, device=scores.device)
    # Map selected edges back to old nodes. A new leaf gets old ID zero.
    lookup = options.flatten(1).new_zeros((n, (r+1)*k))
    orig = lookup.scatter_(1, old, ids[None].expand(n, r)).gather(1, selected)
    same = (orig[:, None, :] == parent[:, :, None]) & (parent[:, :, None] > 0)
    new_parent = (same*ids).sum(-1)
    # Each child inherits exactly the parent's old path in the new row order.
    paths = F.pad(tree.visible, (1, 0, 1, 0))
    batch = torch.arange(n, device=scores.device)
    inherited = paths[batch[:, None, None], parent[:, :, None], orig[:, None, :]]
    visible = inherited | (ids[:, None] == ids[None, :])
    return Packed(lane, depth.gather(1, parent)+1, visible, new_parent)
