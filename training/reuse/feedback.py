"""Choose one of two equally wide draft trees using committed tokens only.

One target verification pays for the chosen tree. A transition through a
nonfinal emitted token guarantees one extra token of advance. Record the
difference now and retain the surviving branch for later observations.
All comparisons are conditional on a single greedy answer.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .best import reference
from .extension import visits
from .fork import progress_on_reference
from .ranking_bounds import minimum

POLICIES = ("original", "half", "credit", "vote", "reverse", "half_ties", "progress")


@dataclass
class Pair:
    """Track the two tree positions for one visit, with zero for the root."""
    original: dict
    half: dict
    a: int | None = 0
    b: int | None = 0

    def observe(self, token):
        first = self.a is not None and self.b is not None
        if self.a is not None:
            self.a = self.original.get((self.a, token))
        if self.b is not None:
            self.b = self.half.get((self.b, token))
        gain = int(self.b is not None) - int(self.a is not None)
        return gain, gain if first else 0

    def alive(self, selected):
        return (self.b if selected else self.a) is not None


class Feedback:
    """Each request starts with empty history. No token scores or labels enter choose()."""

    def __init__(self, depth):
        if type(depth) is not int or depth < 1:
            raise ValueError("Positive proposal depth required")
        self.depth = depth
        self.pending = []
        self.credit = self.votes = self.decisions = self.tokens = self.calls = 0
        self.delayed = self.peak = 0

    def choose(self, policy):
        choices = dict(original=False, half=True, credit=self.credit > 0,
                       vote=self.votes > 0, reverse=self.credit < 0,
                       half_ties=self.credit >= 0,
                       progress=2*self.tokens < self.calls*(self.depth+1))
        return int(choices[policy])

    def observe(self, edges, selected, emitted, done):
        if not emitted or selected not in (0, 1) or len(emitted) > self.depth+1:
            raise ValueError("Inconsistent verified block")
        pair = Pair(*edges)
        self.pending.append(pair)
        self.peak = max(self.peak, len(self.pending))
        self.calls += 1
        self.tokens += len(emitted)
        for j, token in enumerate(emitted):
            last = j == len(emitted)-1
            if last and done:
                # Both advances stop at the last available token, even on a match.
                self.pending.clear()
                return
            for old in self.pending:
                gain, vote = old.observe(token)
                self.credit += gain
                self.votes += vote
                self.decisions += abs(vote)
                self.delayed += abs(gain)*int(old is not pair)
            if pair.alive(selected) == last:
                raise ValueError("Verification stopped too soon or crossed a missing edge")
            self.pending = [p for p in self.pending if p.a is not None or p.b is not None]


def edge_tables(tree, ids):
    """Use token IDs because a candidate's index changes across proposal rounds."""
    tokens = tree.tokens(ids).tolist()
    for parents, row in zip(tree.parent.tolist(), tokens, strict=True):
        out = {}
        for node, (p, token) in enumerate(zip(parents, row, strict=True), 1):
            if not 0 <= p < node or (p, token) in out:
                raise ValueError("Malformed draft tree")
            out[p, token] = node
        yield out


def prepare(table, expected):
    """The evaluator retains both full routes for audit and hindsight bounds."""
    ids, scores, labels = (table[k] for k in ("candidates", "scores", "target"))
    n, depth = labels.shape
    if not n or expected["starts"] != n:
        raise ValueError("Changed number of anchor positions")
    left = torch.arange(n, 0, -1)
    arms, edges = [], []
    for scale, name in ((1, "original"), (2, "half")):
        tree = reference((scores.float()/scale).log_softmax(-1), 31)
        steps = progress_on_reference(tree, labels, left).tolist()
        if len(visits(steps)) != expected[name]:
            raise ValueError("Fixed tree disagrees with its original replay")
        arms.append(steps)
        edges.append(list(edge_tables(tree, ids)))
    if minimum(list(zip(*arms, strict=True))) != expected["choose_two"]:
        raise ValueError("Invalid lower bound")
    return depth, arms, list(zip(*edges, strict=True))


def suffix(steps):
    cost = [0]*(len(steps)+1)
    for i in reversed(range(len(steps))):
        cost[i] = 1+cost[i+steps[i]]
    return cost


def stopping_limits(steps):
    """Allow each nonfinal step to end early while preserving at least one token."""
    full = minimum([(j,) for j in steps], allow_stop=True)
    n = len(steps)
    short = [max(1, j-1) if i+j < n else j for i, j in enumerate(steps)]
    return full, len(visits(short))


def route(policy, answer, depth, arms, edges):
    """Only the verifier reads the saved answer. The policy sees its emitted slice."""
    state = Feedback(depth)
    n = len(answer)-1
    if n != len(edges) or any(len(v) != n for v in arms):
        raise ValueError("Mismatched reference and tree tables")
    starts, choices = [], []
    i = 0
    while i < n:
        selected = state.choose(policy)
        j = i+arms[selected][i]
        starts.append(i)
        choices.append(selected)
        state.observe(edges[i], selected, answer[i+1:j+1], j == n)
        i = j
    # Full differences and future costs enter only after the last decision.
    differences = [arms[1][i]-arms[0][i] for i in starts]
    if (state.tokens != n or state.pending or state.credit != sum(differences)
            or state.votes != sum((x > 0)-(x < 0) for x in differences)
            or state.decisions != sum(x != 0 for x in differences)):
        raise ArithmeticError("Feedback failed to recover the paired advances")
    ref = suffix(arms[0])
    impacts = [ref[i]-1-ref[i+arms[a][i]] for i, a in zip(starts, choices, strict=True)]
    if ref[0]-state.calls != sum(impacts):
        raise ArithmeticError("Unexplained change in Qwen calls")
    return dict(policy=policy, calls=state.calls, use_half=sum(choices),
                switches=sum(x != y for x, y in zip(choices, choices[1:])),
                half_longer=sum(x > 0 for x in differences),
                original_longer=sum(x < 0 for x in differences),
                credit=state.credit, delayed=state.delayed, peak=state.peak,
                saved=sum(max(0, x) for x in impacts), added=-sum(min(0, x) for x in impacts))


def evaluate(table, answer, expected):
    depth, arms, edges = prepare(table, expected)
    stop, short = stopping_limits(arms[0])
    for policy in POLICIES:
        result = route(policy, answer, depth, arms, edges)
        if result["calls"] < expected["choose_two"]:
            raise ArithmeticError("Adaptive method beat the optimal two-tree route")
        yield dict(**result, hindsight=expected["choose_two"], stop_early=stop, stop_one=short)
