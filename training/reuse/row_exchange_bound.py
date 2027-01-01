"""Bound repeated verifier exchanges on known, fixed answer traces.

Each step allows KEEP or one directed 16-row transfer among live owners.
The two optima can have different witnesses. Neither witness is a policy:
the search sees future labels unavailable at serving time.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
from itertools import count, permutations

from .row_transfer import NARROW, BASE, WIDE, suffixes


class Owner:
    def __init__(self, answer):
        fixed, self.best = suffixes(answer)
        self.stop = len(answer.advance)
        self.edges = [tuple(i+row[k] for k in (NARROW, BASE, WIDE))
                      for i, row in enumerate(answer.advance)]
        self.edges.append((self.stop,)*3)
        self.longest = [0]*(self.stop+1)
        for i in reversed(range(self.stop)):
            self.longest[i] = 1 + max(self.longest[j] for j in self.edges[i])
        self.cost = [fixed]

    def minimum(self, position, window):
        """Allow arbitrary widths while some other owner could still be live."""
        window = min(window, self.longest[position])
        while len(self.cost) <= window:
            prev = self.cost[-1]
            row = [1+min(prev[a], prev[b], prev[c]) for a, b, c in self.edges]
            row[-1] = 0
            self.cost.append(row)
        return self.cost[window][position]


def remaining(owners, state):
    """Compute a lower bound with independent choices and a feasible KEEP suffix."""
    longest = [o.longest[p] for o, p in zip(owners, state, strict=True)]
    best, fixed = [], []
    for i, (o, p) in enumerate(zip(owners, state, strict=True)):
        window = max(longest[:i]+longest[i+1:])
        best.append(o.minimum(p, window))
        fixed.append(o.cost[0][p])
    return (max(best), sum(best)), (max(fixed), sum(fixed))


def successors(owners, state):
    """Coalesce actions with exactly the same four next offsets."""
    edges = [o.edges[p] for o, p in zip(owners, state, strict=True)]
    live = [i for i, (o, p) in enumerate(zip(owners, state, strict=True)) if p < o.stop]
    base = [r[1] for r in edges]
    seen = {tuple(base)}
    yield len(live), tuple(base), None
    for i, j in permutations(live, 2):
        step = base.copy()
        step[i], step[j] = edges[i][0], edges[j][2]
        key = tuple(step)
        if key not in seen:
            seen.add(key)
            yield len(live), key, (i, j)


@dataclass(frozen=True)
class Witness:
    rounds: int
    active: int
    transfers: tuple
    expanded: int


def replay(owners, plan):
    """Recompute the selected route and reject any illegal or trailing exchanges."""
    state = [0]*4
    t = active = index = 0
    while live := [i for i, o in enumerate(owners) if state[i] < o.stop]:
        width = [1]*4
        if index < len(plan) and plan[index][0] == t:
            _, donor, receiver = plan[index]
            if donor == receiver or donor not in live or receiver not in live:
                raise ValueError("Transfers need two live owners")
            width[donor], width[receiver] = 0, 2
            index += 1
        for i in live:
            state[i] = owners[i].edges[state[i]][width[i]]
        active += len(live)
        t += 1
    if index != len(plan):
        raise ValueError("Unexpected transfer after completion or outside route order")
    return t, active


def optimum(owners, objective, *, limit=500_000):
    """Search exactly, or fail explicitly when the state limit is reached.

    At identical offsets the set of feasible continuations is identical.
    Keep only the lowest cost to those offsets for the objective at hand.
    A feasible suffix always supplies an upper bound. Stop when every
    remaining lower bound meets it. No ordering of different offsets is
    assumed, since faster current progress can worsen the next round.
    """
    if (len(owners) != 4 or objective not in ("rounds", "active")
            or type(limit) is not int or limit < 1):
        raise ValueError("Expected four owners, a supported cost and a positive state limit")
    col = int(objective == "active")
    ticket = count()
    start = (0,)*4
    lower, upper = remaining(owners, start)
    best, witness = upper, ()
    costs = {start: 0}
    queue = [(lower[col], 0, next(ticket), start, 0, 0, ())]
    expanded = 0
    while queue:
        bound, _, _, state, t, visits, plan = heapq.heappop(queue)
        if bound >= best[col]:
            break
        if costs[state] != (t, visits)[col]:
            continue
        expanded += 1
        for k, nxt, action in successors(owners, state):
            nt, nv = t+1, visits+k
            cost = (nt, nv)[col]
            if cost >= min(costs.get(nxt, best[col]), best[col]):
                continue
            lo, hi = remaining(owners, nxt)
            bound = cost+lo[col]
            if bound >= best[col]:
                continue
            path = plan if action is None else plan+((t, *action),)
            if cost+hi[col] < best[col]:
                best, witness = (nt+hi[0], nv+hi[1]), path
            if bound < best[col]:
                if len(costs) >= limit and nxt not in costs:
                    raise RuntimeError("Search limit reached before proving optimality")
                costs[nxt] = cost
                heapq.heappush(queue, (bound, -cost, next(ticket), nxt, nt, nv, path))
    if best != replay(owners, witness):
        raise ArithmeticError("The optimum lacks a feasible route")
    return Witness(*best, witness, expanded)


def certify(group):
    if len(group) != 4 or len({a.key for a in group}) != 4:
        raise ValueError("Expected four distinct answers")
    owners = [Owner(a) for a in group]
    bounds, keep = remaining(owners, (0,)*4)
    out = {"lower": bounds, "keep": keep}
    for key in ("rounds", "active"):
        found = optimum(owners, key)
        out[key] = dict(rounds=found.rounds, active=found.active, expanded=found.expanded,
                        edits=len(found.transfers))
    return out
