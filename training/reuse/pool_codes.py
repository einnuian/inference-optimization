"""Choose Compact candidates using one vocabulary projection of predecessor codes.

A provisional 16-token transition grid supplies one estimate per prediction
position. The dense correction uses all positions in a single matrix product.
Each final edge is then scored using its actual parent inside the new grid.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .mtp_tree import Grid, factors, propose, shortlist
from .pool_tree import KEEP, scan
from .wide import prefix_maps

RULES = ("independent_top", "independent_mean", "path", "distribution")
POLICIES = ("recursive", "parallel", *RULES)


def local_grid(head, base, anchor, ids):
    """Return scores and the same low-rank codes that produced them."""
    n, depth, k = ids.shape
    prev = torch.cat((anchor[:, None, None].expand(n, 1, k), ids[:, :-1]), 1)
    codes, weight = factors(head, prev)
    selected = weight.index_select(0, ids.flatten()).view(n, depth, k, -1)
    logits = base.gather(-1, ids).unsqueeze(2) + codes @ selected.transpose(-1, -2)
    return Grid(ids, logits.float()), codes, weight


def predict_codes(grid, codes, unaries, rule):
    """Estimate the predecessor of each slot. Position one has a known parent."""
    if rule not in RULES or codes.shape[:3] != grid.candidates.shape or unaries.shape != grid.candidates.shape:
        raise ValueError("Expected the same provisional tokens, codes and ranking rule")
    if rule in ("independent_top", "path"):
        lanes = (unaries.argmax(-1, keepdim=True) if rule == "independent_top"
                 else prefix_maps(grid.scores.argmax(-1)))
        # The next position already stores the code for each current token.
        indices = torch.cat((torch.zeros_like(lanes[:, :1]), lanes[:, :-1]), 1)
        return codes.gather(2, indices.unsqueeze(-1).expand(-1, -1, -1, codes.size(-1))).squeeze(2)
    if rule == "independent_mean":
        p = unaries.float().softmax(-1)
    else:
        p = scan(grid.scores.softmax(-1))
    average = (p[:, :-1, :, None] * codes[:, 1:].float()).sum(2)
    return torch.cat((codes[:, :1, 0], average.to(codes.dtype)), 1)


def seed(head, base, anchor):
    if base.ndim != 3 or base.size(1) < 1 or anchor.shape != (base.size(0),):
        raise ValueError("Expect one confirmed token and at least one slot per proposal")
    ids = shortlist(base, KEEP)
    return (*local_grid(head, base, anchor, ids), base.gather(-1, ids))


def finish(head, base, anchor, initial, rule):
    grid, codes, weight, unary = initial
    prediction = predict_codes(grid, codes, unary, rule)
    hints = base + F.linear(prediction, weight)
    chosen = shortlist(hints, KEEP)
    # Hold the local dot product and rounding convention fixed across all four rules.
    return local_grid(head, base, anchor, chosen)[0]


def estimate(head, base, anchor, rule):
    """Deployable route. Each code depends only on inputs available when drafting."""
    return finish(head, base, anchor, seed(head, base, anchor), rule)


def variants(head, base, anchor, k):
    if k != KEEP:
        raise ValueError("This experiment uses 16 predecessors and 16 successors")
    for key in ("recursive", "parallel"):
        grid = propose(head, base, anchor, key)
        yield key, grid.candidates, grid.scores.log_softmax(-1)
    initial = seed(head, base, anchor)
    for rule in RULES:
        grid = finish(head, base, anchor, initial, rule)
        yield rule, grid.candidates, grid.scores.log_softmax(-1)
