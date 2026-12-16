"""Compute the value of feasible swaps in a fixed-size speculative tree.

The caller supplies costs of the original rounds. An edit can have a
different immediate cost, even when it leaves the next prefix unchanged.
Everything after that round uses the unmodified policy.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .best import reference
from .discount import rankings
from .fork import progress_on_reference
from .leaf_value import Move, suffix

DROP = 8
ADMIT = 32
FEATURES = (
    "depth", "path_log_mass", "edge_log_mass", "parent_log_mass", "weakest_edge",
    "previous_edge", "entropy", "gap", "winner_gap", "rank", "root_entropy",
    "root_gap", "priority_gap", "preferred_children", "max_depth", "level_size",
    "relative_depth", "path_entropy", "path_greedy", "parent_leaf",
)


@dataclass(frozen=True)
class Offers:
    """Columns contain removable leaves first and candidate insertions second."""
    x: torch.Tensor
    valid: torch.Tensor
    depth: torch.Tensor
    parent: torch.Tensor
    lane: torch.Tensor
    removed: torch.Tensor
    tree: object

    def feasible(self):
        # Inserting under a removed leaf would leave its new child orphaned.
        return (self.valid[:, :DROP, None] & self.valid[:, None, DROP:] &
                (self.removed[:, :, None] != self.parent[:, None, DROP:]))


def offers(scores, *, rule="original"):
    """Select alternatives using only the scores available before verification."""
    if scores.device.type != "cpu" or scores.ndim != 4:
        raise ValueError("Expected one CPU trajectory")
    n, depth, k, _ = scores.shape
    logp = rankings(scores)[rule]
    tree = reference(logp, 31)
    b = torch.arange(n)
    r = b[:, None]
    pad = torch.zeros(n, 1, dtype=torch.long)
    lane = torch.cat([pad, tree.lane], 1)
    level = torch.cat([pad, tree.depth], 1)
    parents = torch.cat([pad, tree.parent], 1)
    edge = logp[r, level.clamp_max(depth-1), lane]
    # The fixed and confidence rules discount a whole row. Compute entropy
    # conditional on that row, while ranking paths with the discount intact.
    conditional = edge if rule in ("original", "half") else edge.log_softmax(-1)
    entropy = -(conditional.exp()*conditional).sum(-1)
    top = edge.topk(2, -1).values
    gap = top[..., 0]-top[..., 1]
    chosen = torch.zeros_like(edge, dtype=torch.bool)
    chosen[r, tree.parent, tree.lane] = True
    leaf = ~chosen.any(-1)
    if leaf[:, 0].any() or (chosen.sum((1, 2)) != 31).any():
        raise ValueError("Invalid tree")
    mass = torch.zeros(n, 32)
    last, weakest, uncertainty, greedy = (torch.zeros_like(mass) for _ in range(4))
    greedy[:, 0] = 1
    for child in range(1, 32):
        p = parents[:, child]
        local = edge[b, p, lane[:, child]]
        last[:, child] = local
        mass[:, child] = mass[b, p]+local
        weakest[:, child] = torch.minimum(weakest[b, p], local)
        uncertainty[:, child] = uncertainty[b, p]+entropy[b, p]
        greedy[:, child] = greedy[b, p]*(local == top[b, p, 0])
    # Removals follow reverse selection order. Tied frontier scores use parent, lane.
    removed = (leaf.long()*torch.arange(32)).topk(DROP, 1).values
    frontier = (mass[:, :, None]+edge).masked_fill(chosen | (level >= depth)[:, :, None], -torch.inf)
    future = frontier.flatten(1).argsort(dim=1, descending=True, stable=True)[:, :ADMIT]
    add_ok = torch.isfinite(frontier.flatten(1).gather(1, future))
    valid = torch.cat([removed > 0, add_ok], 1)
    p = torch.cat([parents.gather(1, removed), future//k], 1)
    a = torch.cat([lane.gather(1, removed), future%k], 1)
    step = level[r, p]+1
    local, peak = edge[r, p, a], top[r, p, 0]
    score = mass[r, p]+local
    rank = (edge[r, p] > local[:, :, None]).sum(-1)
    counts = (level[:, None] == step[:, :, None]).sum(-1)
    deepest = level.amax(1, keepdim=True).expand_as(step)
    x = torch.stack([
        step, score, local, mass[r, p], torch.minimum(weakest[r, p], local),
        last[r, p], entropy[r, p], gap[r, p], peak-local, rank,
        entropy[:, :1].expand_as(score), gap[:, :1].expand_as(score),
        score-mass[:, -1:], chosen.sum(-1)[r, p], deepest, counts,
        step/deepest, (uncertainty[r, p]+entropy[r, p])/step,
        greedy[r, p]*(local == peak), leaf[r, p],
    ], -1)
    result = Offers(x.masked_fill(~valid[:, :, None], 0.), valid, step, p, a, removed, tree)
    if not torch.isfinite(result.x).all() or not result.feasible().flatten(1).any(1).all():
        raise ValueError("Missing feasible substitutions or nonfinite features")
    return result


@dataclass(frozen=True)
class Effects:
    advance: torch.Tensor
    tails: torch.Tensor
    hit: torch.Tensor
    value: torch.Tensor

    unit_cost: bool

    def swaps(self, proposed, immediate=None):
        """Return attainable progress and cost saved for every eligible edit.

        Supply a measured cost for each *edited* initial round to express
        the answer in units of elapsed time. Unit-call counts use None.
        """
        feasible = proposed.feasible()
        base = self.advance[:, None, None]
        delta = self.hit[:, None, DROP:].long()-self.hit[:, :DROP, None].long()
        future = self.value[:, None, DROP:]-self.value[:, :DROP, None]
        i = torch.arange(len(self.advance))
        if immediate is None:
            if not self.unit_cost:
                raise ValueError("Supply measured edited costs for non-unit rounds")
            saved = future
        else:
            if (immediate.shape != feasible.shape or not torch.isfinite(immediate[feasible]).all()
                    or (immediate[feasible] <= 0).any()):
                raise ValueError("Each feasible action needs a positive observed cost")
            current = self.tails[:-1]-self.tails[i+self.advance]
            saved = future+current[:, None, None]-immediate
        return (base+delta).masked_fill(~feasible, 0), saved.masked_fill(~feasible, float("nan"))


def effects(proposed, target, costs=None):
    """Compute conditional labels after constructing all candidate features."""
    tree = proposed.tree
    n = len(target)
    if (n != len(proposed.x) or target.dtype != torch.long or target.ndim != 2
            or target.shape[1] < int(tree.depth.max()) or (target < -1).any() or (target >= 16).any()):
        raise ValueError("Expected a target lane or -1 at every position")
    room = torch.arange(n, 0, -1)
    advance = progress_on_reference(tree, target, room).long()
    moves = [Move(x, False, False) for x in advance.tolist()]
    tails = torch.tensor(suffix(moves, costs), dtype=torch.float64)
    b = torch.arange(n)[:, None]
    reaches = torch.ones(n, 32, dtype=torch.bool)
    for j in range(31):
        reaches[:, j+1] = reaches.gather(1, tree.parent[:, j:j+1]).squeeze(1) & (
            target.gather(1, tree.depth[:, j:j+1]-1).squeeze(1) == tree.lane[:, j])
    # If the token is the last in the answer, a correction reaches the same
    # end state. Including the leaf earns no additional progress in that case.
    d = proposed.depth
    hit = (proposed.valid & reaches[b, proposed.parent] & (d < room[:, None]) &
           (target[b, (d-1).clamp_max(target.size(1)-1)] == proposed.lane))
    cursor = b+d
    value = torch.where(hit, tails[cursor.clamp_max(n)]-tails[(cursor+1).clamp_max(n)], 0.)
    if ((hit[:, :DROP].sum(1) > 1).any() or (hit[:, DROP:].sum(1) > 1).any()
            or (hit[:, :DROP, None] & hit[:, None, DROP:] & proposed.feasible()).any()
            or (hit[:, :DROP] & (d[:, :DROP]+1 != advance[:, None])).any()
            or (hit[:, DROP:] & (d[:, DROP:] != advance[:, None])).any()):
        raise ValueError("Incompatible labels for the realized path")
    return Effects(advance, tails, hit, value, costs is None)


def single_edit(advance, costs, cursor, new_step, edited_cost):
    """The same action can change immediate cost, successor cost or both."""
    if (not 0 <= cursor < len(advance) or not 1 <= new_step <= len(advance)-cursor
            or not math.isfinite(edited_cost) or edited_cost <= 0):
        raise ValueError("Invalid intervention")
    base = suffix([Move(x, False, False) for x in advance], costs)
    return base[cursor]-edited_cost-base[cursor+new_step]
