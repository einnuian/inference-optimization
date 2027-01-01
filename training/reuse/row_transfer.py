"""Measure one exchange of verifier rows on a fixed quartet of answers.

Each request starts at the same time. A transfer moves 16 rows from one
live request to another for one round. Every subsequent width returns to 32.
Only the evaluator sees the verified advances or the remaining answer lengths.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
import math

# compile_answer stores eight cumulative advances, one for each block of eight rows.
NARROW, BASE, WIDE = 1, 3, 5
RULES = ("mass", "history", "lag")


@dataclass(frozen=True)
class Effect:
    round: int
    donor: int
    receiver: int
    tokens: int  # Net extra progress in the current round
    rounds: int  # Group rounds saved through completion
    active: int  # Live request visits saved through completion
    moved: bool  # At least one owner advances by a different amount
    changed_finish: bool
    chosen: tuple[str, ...]


@dataclass(frozen=True)
class Study:
    rounds: int
    active: int
    floor_rounds: int
    floor_active: int
    live: tuple[int, ...]
    effects: tuple[Effect, ...]


def suffixes(answer):
    """Count visits at every offset under KEEP and under independent free choices."""
    n = len(answer.advance)
    if len(answer.gain) != n:
        raise ValueError("Missing proposal scores")
    fixed, minimum = [0]*(n+1), [0]*(n+1)
    for i in reversed(range(n)):
        row, gain = answer.advance[i], answer.gain[i]
        if (len(row) != 8 or any(type(v) is not int or not 1 <= v <= n-i for v in row)
                or any(a > b for a, b in zip(row, row[1:]))):
            raise ValueError("Expected nested advances within the response")
        if (len(gain) != 8 or gain[0] < 1 or any(not math.isfinite(x) or x < 0 for x in gain)
                or any(b > a+1e-6 for a, b in zip(gain, gain[1:]))):
            raise ValueError("Invalid marginal path mass")
        fixed[i] = 1 + fixed[i+row[BASE]]
        minimum[i] = 1 + min(minimum[i+row[k]] for k in (NARROW, BASE, WIDE))
    return fixed, minimum[0]


def choose(rule, emitted, gain):
    """Score only the current proposals and prior progress. None means KEEP."""
    if rule not in RULES:
        raise ValueError("Unknown transfer rule")
    # Each row has the same price, so its charge cancels in a fixed-size exchange.
    lost = {i: sum(g[2:4]) for i, g in gain.items()}
    added = {i: sum(g[4:6]) for i, g in gain.items()}
    projected = {i: emitted[i] + sum(g[:4]) for i, g in gain.items()}
    best, action = 0., None
    for d, r in permutations(sorted(gain), 2):
        if rule == "mass":
            value = added[r] - lost[d]
        elif rule == "history":
            # The common (rounds+1) factor in quartet_width cancels.
            value = added[r]/(emitted[r]+1) - lost[d]/(emitted[d]+1)
        else:
            changed = dict(projected)
            changed[d] = emitted[d] + sum(gain[d][:2])
            changed[r] = emitted[r] + sum(gain[r][:6])
            value = min(changed.values()) - min(projected.values())
        if value > best:
            best, action = value, (d, r)
    return action


def _route(group, rule=None):
    """Walk the policy's own offsets and retire each request at its last token."""
    pos = {i: 0 for i, a in enumerate(group) if a.advance}
    while pos:
        gain = {i: group[i].gain[p] for i, p in pos.items()}
        action = choose(rule, pos, gain) if rule else None
        yield pos, gain, action
        widths = {action[0]: NARROW, action[1]: WIDE} if action else {}
        nxt = {}
        for i, p in pos.items():
            table = group[i].advance
            end = p + table[p][widths.get(i, BASE)]
            if not p < end <= len(table):
                raise ValueError("Invalid replay advance")
            if end < len(table):
                nxt[i] = end
        pos = nxt


def study(group):
    """Compare all directed transfers at each actual width-32 baseline round."""
    if len(group) != 4 or len({a.key for a in group}) != 4:
        raise ValueError("Expected four distinct answers")
    fixed, floors = zip(*(suffixes(a) for a in group))
    done = [f[0] for f in fixed]
    rounds, active = max(done), sum(done)
    live, effects = [], []
    for t, (pos, gain, _) in enumerate(_route(group)):
        live.append(len(pos))
        if len(pos) < 2:
            continue
        picks = {rule: choose(rule, pos, gain) for rule in RULES}
        for d, r in permutations(pos, 2):
            ends = done.copy()
            delta = []
            for i, width in ((d, NARROW), (r, WIDE)):
                p = pos[i]
                row = group[i].advance[p]
                delta.append(row[width] - row[BASE])
                ends[i] = t + 1 + fixed[i][p+row[width]]
            chosen = tuple(k for k, v in picks.items() if v == (d, r))
            effects.append(Effect(t, d, r, sum(delta), rounds-max(ends), active-sum(ends),
                                  any(delta), ends != done, chosen))
    if len(live) != rounds or sum(live) != active:
        raise ArithmeticError("Suffix counts disagree with fixed-width replay")
    return Study(rounds, active, max(floors), sum(floors), tuple(live), tuple(effects))


def rollout(group, rule):
    """Apply the rule repeatedly on its own route, with at most one transfer per round."""
    if rule not in RULES or len(group) != 4 or len({a.key for a in group}) != 4:
        raise ValueError("Expected a known rule and four distinct answers")
    rounds = active = edits = 0
    for pos, _, action in _route(group, rule):
        rounds += 1
        active += len(pos)
        edits += int(action is not None)
    return dict(rounds=rounds, active=active, edits=edits)
