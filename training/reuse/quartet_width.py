"""Replay allocation of verifier rows across four simultaneous requests.

A row holds either one anchor or one candidate in one request's proposal.
Only the path probabilities and previously emitted token counts reach the
allocator. The replay reads reference labels after the allocator returns.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .best import reference
from .extension import visits
from .fork import progress_on_reference
from .ranking_bounds import minimum

STEP = 8
WIDTHS = tuple(range(STEP, 65, STEP))
BASE = (16, 32)
RULES = ("fixed", "mass", "history", "relative", "equal_reuse", "mass_reuse", "history_reuse")


@dataclass(frozen=True)
class Answer:
    key: int
    # Each value is the predicted marginal contribution of the next eight rows.
    gain: list
    # The simulator owns the observed advances for all widths at each prefix.
    advance: list
    oracle: int


def compile_answer(item):
    """Recover all eight nested proposal widths from a single search."""
    if not item.table:
        if item.limits["original"]:
            raise ValueError("A prefill-only answer requires zero verification calls")
        return Answer(item.key, [], [], 0)
    scores, target = item.table["scores"], item.table["target"]
    n, depth = target.shape
    if (depth not in (7, 31) or scores.shape != (n, depth, 16, 16) or
            target.dtype != torch.long or target.min() < -1 or target.max() >= 16):
        raise ValueError("Expected the frozen Compact or DSpine grids")
    logp = scores.float().log_softmax(-1)
    tree = reference(logp, 63)
    rows = torch.arange(n)
    remaining = torch.arange(n, 0, -1)
    mass = torch.zeros(n, 64)
    hit = torch.ones(n, 64, dtype=torch.bool)
    for j in range(1, 64):
        parent = tree.parent[:, j-1]
        token = tree.lane[:, j-1]
        slot = tree.depth[:, j-1]-1
        prev = torch.where(parent == 0, 0, tree.lane[rows, (parent-1).clamp_min(0)])
        mass[:, j] = mass[rows, parent]+logp[rows, slot, prev, token]
        hit[:, j] = hit[rows, parent] & (token == target[rows, slot])
    if (mass[:, 1:] > mass[:, :-1]).any():
        raise ValueError("Search must return nodes in descending path probability")
    gain = mass.exp().view(n, 8, 8).sum(-1)
    advance = torch.minimum(hit.long().cumsum(-1)[:, 7::8], remaining[:, None])
    # Check the original route and four independently sized fixed-width searches.
    for width in (8, 16, 32, 48, 64):
        other = tree if width == 64 else reference(logp, width-1)
        checks = progress_on_reference(other, target, remaining)
        if not torch.equal(advance[:, width//STEP-1], checks):
            raise ValueError("Width truncation changes accepted prefixes")
    if len(visits(advance[:, 3].tolist())) != item.limits["original"]:
        raise ValueError("Different fixed-width route")
    table = advance.tolist()
    return Answer(item.key, gain.tolist(), table, minimum(table))


def allocate(rule, base, gain, emitted, rounds):
    """Assign blocks of eight rows with a mandatory first block per live request."""
    n = len(gain)
    if (rule not in RULES or base not in BASE or not 1 <= n <= 4 or len(emitted) != n
            or type(rounds) is not int or rounds < 0
            or any(type(k) is not int or k < rounds for k in emitted)
            or any(len(g) != 8 or g[0] < 1 or any(not math.isfinite(x) or x < 0 for x in g)
                   or any(y > x+1e-6 for x, y in zip(g, g[1:])) for g in gain)):
        raise ValueError("Invalid widths, history or marginal values")
    if rule == "fixed":
        return [base]*n
    total = min((4 if rule.endswith("_reuse") else n)*base, n*64)
    blocks = [1]*n
    # One common pseudo-observation keeps all four weights equal at the first round.
    weight = [1.]*n
    if rule.startswith("history"):
        weight = [(rounds+1)/(k+1) for k in emitted]
    elif rule == "relative":
        weight = [1./sum(g[:base//STEP]) for g in gain]
    for _ in range(total//STEP-n):
        def priority(i):
            if rule == "equal_reuse":
                return (-blocks[i], -i)
            return (weight[i]*gain[i][blocks[i]], -blocks[i], -i)
        best = max((i for i in range(n) if blocks[i] < 8), key=priority)
        blocks[best] += 1
    return [v*STEP for v in blocks]


def simulate(group, base, rule):
    """Charge one launch for all live requests and one row per verified position."""
    if len(group) != 4 or len({x.key for x in group}) != 4 or rule not in RULES or base not in BASE:
        raise ValueError("Expected a fixed group of four distinct replies")
    cursor = [0]*4
    done = [0]*4
    total = sum(len(x.advance) for x in group)
    rounds = rows = active = varied = 0
    while sum(cursor) < total:
        live = [i for i, x in enumerate(group) if cursor[i] < len(x.advance)]
        sizes = allocate(rule, base, [group[i].gain[cursor[i]] for i in live],
                         [cursor[i] for i in live], rounds)
        limit = (4 if rule.endswith("_reuse") else len(live))*base
        if (len(sizes) != len(live) or any(v not in WIDTHS for v in sizes)
                or sum(sizes) != min(limit, 64*len(live))):
            raise ValueError("Invalid row allocation")
        rounds += 1
        rows += sum(sizes)
        active += len(live)
        varied += int(len(set(sizes)) > 1)
        for i, width in zip(live, sizes, strict=True):
            step = group[i].advance[cursor[i]][width//STEP-1]
            if not 1 <= step <= len(group[i].advance)-cursor[i]:
                raise ValueError("Advance lies outside the reference")
            cursor[i] += step
            done[i] = rounds
    bound = max(x.oracle for x in group)
    if max(done) != rounds or sum(done) != active or bound > rounds:
        raise ValueError("Inconsistent completion times or hindsight bound")
    return dict(tokens=total, rounds=rounds, active=active, rows=rows, unequal=varied, lower=bound,
                **{f"finish_{i}": v for i,v in enumerate(done)})
