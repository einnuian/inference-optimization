"""Give a fixed number of verifier rows to first-order draft alternatives.

At every depth, take the runner-up once, then follow the greedy table. All
paths use one transition grid. A parallel prefix scan composes the row maps.
The target's history must stay distinct even after draft paths rejoin.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .wide import prefix_maps


@dataclass
class Packed:
    """Anchor excluded. Depth starts at one. Every row sees its own input."""
    lane: torch.Tensor
    depth: torch.Tensor
    visible: torch.Tensor
    parent: torch.Tensor

    def tokens(self, candidates):
        n = candidates.size(-1)
        return candidates.flatten(1).gather(1, (self.depth-1)*n+self.lane)


def paths(scores, alternatives=1, temperature=1.):
    """Return all greedy suffixes with one changed decision per non-primary path."""
    if (scores.ndim != 4 or scores.size(2) != scores.size(3)
            or not 1 <= alternatives < scores.size(2) or scores.size(1) < 1 or temperature <= 0):
        raise ValueError("Expected N x draft length x K x K and valid choices")
    n, d, k, _ = scores.shape
    branch = torch.arange(d*alternatives+1, device=scores.device)
    fork = (branch-1)//alternatives
    slot = torch.arange(d, device=scores.device)
    rank = (branch-1) % alternatives + 1
    which = torch.where(slot[None] == fork[:, None], rank[:, None], 0)
    order = scores.argsort(dim=-1, descending=True, stable=True)
    maps = order[:, None].expand(-1, len(branch), -1, -1, -1).gather(
        -1, which[None, :, :, None, None].expand(n, -1, -1, k, -1)).squeeze(-1)
    lane = prefix_maps(maps.flatten(0, 1)).view(n, -1, d)
    previous = F.pad(lane[:, :, :-1], (1, 0))
    logp = (scores.float()/temperature).log_softmax(-1).flatten(2)
    edge = logp.gather(2, (previous*k+lane).transpose(1, 2)).transpose(1, 2)
    cumulative = edge.cumsum(-1)
    # Before its fork a path duplicates the main branch. Count those nodes once.
    return lane, cumulative.masked_fill(slot[None] < fork[:, None], -torch.inf), fork


def pack(scores, rows=15, *, alternatives=1, temperature=1., keep=0, path_order=False):
    """Choose the most probable distinct prefixes with stable parent-first ties."""
    lane, weight, fork = paths(scores, alternatives, temperature)
    _, d, _, _ = scores.size()
    if not 0 <= keep <= min(d, rows) or not 1 <= rows <= d + alternatives*d*(d+1)//2:
        raise ValueError("Invalid row count")
    # Restricting the ranking to retain a main prefix is useful for ablations.
    if keep:
        weight[:, 0, :keep] = 1.
    selected = weight.flatten(1).argsort(dim=-1, descending=True, stable=True)[:, :rows]
    if path_order:
        # Every retained path becomes a main prefix followed by at most one
        # contiguous side interval, without changing the selected prefix set.
        selected = selected.sort(dim=1).values
    winners = lane.flatten(1).gather(1, selected)
    depth = selected % d + 1
    branch = selected // d
    start = fork[branch]
    # A side node inherits the entire main prefix before the choice that changed.
    same = branch[:, None, :] == branch[:, :, None]
    main = (branch[:, None, :] == 0) & (depth[:, None, :] <= start[:, :, None])
    allowed = (same | main) & (depth[:, None, :] <= depth[:, :, None])
    # Parent zero is the anchor. Number all packed rows from one.
    parent = (allowed & (depth[:, None, :] == depth[:, :, None]-1)).long()
    parent = (parent * torch.arange(1, rows+1, device=scores.device)).sum(-1)
    return Packed(winners, depth, allowed, parent)


def progress_on_reference(tree, labels, remaining):
    """Count the matching chain plus Qwen's correction or bonus, up to the cap."""
    matches = tree.lane == labels.gather(1, tree.depth-1)
    accepted = (~tree.visible | matches[:, None, :]).all(-1)
    steps = accepted.sum(-1)+1
    return torch.minimum(steps, remaining)
