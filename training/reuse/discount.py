"""Allocate a fixed number of verifier rows when the shortlist can miss the next token.

The ranking scores use only the current proposal. The observed answer is
consulted once each policy has its own tree. This is a greedy replay.
"""
from __future__ import annotations

import torch

from .best import reference
from .copy_tree import accepted
from .history_benchmark import explicit

RULES = ("original", "half", "fixed", "confidence")
DEPTHS = {"compact": 7, "dspark": 11, "dspine": 15, "dspine-23": 23, "dspine-long": 31}


def rankings(scores):
    """Map [batch, depth, predecessor, token] to log weights for best-first search."""
    if (scores.ndim != 4 or scores.shape[2:] != (16, 16) or scores.size(0) < 1
            or scores.size(1) not in (7, 11, 15, 23, 31) or not torch.isfinite(scores).all()):
        raise ValueError("Expected a finite 16 by 16 transition table per slot")
    x = scores.float()
    base = x.log_softmax(-1)
    gap = (1-base.amax(-1, keepdim=True).exp()).clamp_min(0)
    # Subtract after normalization so the total mass of the row can fall below one.
    adjustment = -.02-.30*gap.sqrt()
    return dict(original=base, half=(x/2).log_softmax(-1), fixed=base-.25,
                confidence=base+adjustment)


def paths(grid):
    """Return the original greedy chain and four trees at width 31."""
    weights = rankings(grid.scores)
    if grid.candidates.shape != (1, grid.scores.size(1), 16):
        raise ValueError("Expected a single set of candidate IDs")
    # Search the policies together. Each tree expands its own best remaining path.
    tree = reference(torch.cat([weights[k] for k in RULES]), 31)
    ids = tree.tokens(grid.candidates.expand(len(RULES), -1, -1))
    out = {}
    for i, rule in enumerate(RULES):
        selected = type(tree)(*[t[i:i+1] for t in (tree.lane, tree.depth, tree.visible, tree.parent)])
        out[rule] = explicit(ids[i:i+1], selected)
    out["chain"] = tuple(grid.chain()[0].tolist())
    return out


def score(candidates, truth, depth):
    """Count consecutive matches and at most one correction, up to the end."""
    if not truth or set(candidates) != set(RULES) | {"chain"} or depth not in DEPTHS.values():
        raise ValueError("Missing trajectory or unregistered depth")
    chain = candidates["chain"]
    if len(chain) != depth:
        raise ValueError("Incomplete chain")
    k = 0
    for token, label in zip(chain, truth):
        if token != label:
            break
        k += 1
    advances = {"chain": min(k+1, len(truth))}
    for key in RULES:
        nodes = candidates[key]
        if (len(nodes) != 31 or len(set(nodes)) != 31
                or any(not 1 <= len(p) <= depth for p in nodes)):
            raise ValueError("Expected 31 unique prefixes within the requested depth")
        advances[key] = min(1+accepted(nodes, truth), len(truth))
    return advances
