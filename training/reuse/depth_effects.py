"""Attribute call reductions to extra depth or to branching at a fixed depth.

The replay uses the 31-position DSpine proposal throughout. Restricting its
search depth does not model the cost of computing a shorter proposal.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .best import four_reference, reference
from .extension import visits
from .fork import progress_on_reference
from .leaf_value import Move, suffix
from .ranking_bounds import minimum
from .wide import prefix_maps

DEPTHS = (7, 15, 23, 31)
POLICIES = ("chain", "four", "global")


def advance(scores, truth, *, four=True):
    """Compute a restricted greedy chain and two searches over the same scores."""
    n, d = truth.shape
    if (scores.shape != (n, d, 16, 16) or d not in DEPTHS or n < 1
            or truth.dtype != torch.long or truth.min() < -1 or truth.max() >= 16):
        raise ValueError("Unknown depth or lane")
    remaining = torch.arange(n, 0, -1)
    greedy = prefix_maps(scores.argmax(-1)).squeeze(-1)
    hit = (greedy == truth).long().cumprod(1).sum(-1)
    output = {"chain": torch.minimum(remaining, hit+1)}
    logp = scores.float().log_softmax(-1)
    for name, search in (("four", four_reference), ("global", reference)):
        if name == "four" and not four:
            continue
        tree = search(logp, 31)
        work = progress_on_reference(tree, truth, remaining)
        if (work > torch.minimum(remaining, 1+(truth >= 0).long().cumprod(1).sum(-1))).any():
            raise ValueError("A search exceeded its own shortlist")
        output[name] = work
    return {k: x.tolist() for k, x in output.items()}


def extension_bound(work, depth, horizon):
    """Bound the value of a perfect extension of a fixed policy.

    The first depth predictions and their selection stay fixed at each start.
    An extra proposal can advance a round only if every inherited prediction
    matched and enough room remains after the correction. Allow zero to eight
    extra matches independently at each such position. This relaxation ignores
    the cost of the additional proposals and any competition for tree nodes.
    """
    if depth not in DEPTHS or horizon != depth+8 or horizon not in DEPTHS or not work:
        raise ValueError("Expected a single eight-position extension")
    options = []
    for i, step in enumerate(work):
        room = len(work)-i
        if type(step) is not int or not 1 <= step <= min(room, depth+1):
            raise ValueError("Invalid inherited progress")
        cap = min(room, horizon+1) if step == depth+1 else step
        # Keep all nine policies even where several terminate on the same token.
        options.append(tuple(min(step+k, cap) for k in range(horizon-depth+1)))
    route = visits(work)
    extended = [max(row) for row in options]
    best = minimum(options)
    if best > min(len(route), len(visits(extended))):
        raise ValueError("The bound must include the unchanged policy")
    return dict(calls=len(route), extendible=sum(extended[i] > work[i] for i in route),
                full_tail=len(visits(extended)), ideal=best)


@dataclass(frozen=True)
class Effect:
    start: int
    end: int
    advanced: int
    shorter: int
    unchanged: int
    gained: int
    lost: int
    beneficial: int
    harmful: int
    beyond: int


def explain(base, edited, cutoff):
    """Use the edited path to decompose the exact total into one-round changes."""
    if not base or len(edited) != len(base) or cutoff < 1:
        raise ValueError("Require equal answer lengths and a positive cutoff")
    original, path = visits(base), visits(edited)
    costs = suffix([Move(x, False, False) for x in base])
    progress = [edited[i]-base[i] for i in path]
    savings = [costs[i]-1-costs[i+edited[i]] for i in path]
    if sum(savings) != len(original)-len(path):
        raise ValueError("Call decomposition failed")
    return Effect(len(original), len(path), sum(x > 0 for x in progress), sum(x < 0 for x in progress),
                  progress.count(0), sum(max(0, x) for x in savings), sum(max(0, -x) for x in savings),
                  sum(x > 0 for x in savings), sum(x < 0 for x in savings),
                  sum(edited[i] > cutoff+1 for i in path))


def contrasts(work):
    """At each depth compare branching with depth-matched greedy verification."""
    if tuple(work) != DEPTHS or any(set(q) != set(POLICIES) for q in work.values()):
        raise ValueError("Missing an experimental cell")
    for j, d in enumerate(DEPTHS):
        if j:
            h = DEPTHS[j-1]
            base, longer = work[h]["chain"], work[d]["chain"]
            if [min(x, h+1) for x in longer] != base:
                raise ValueError("A chain changed its inherited predictions")
            for p in POLICIES:
                yield f"{p}-{h}", f"{p}-{d}", h, explain(work[h][p], work[d][p], h)
        for a, b in (("chain", "four"), ("chain", "global"), ("four", "global")):
            yield f"{a}-{d}", f"{b}-{d}", d, explain(work[d][a], work[d][b], d)
