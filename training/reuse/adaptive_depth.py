"""Use the last verified advance to choose the next DSpine computation.

Both shapes use one set of published weights and one bank of committed keys
and values. The previous call already returned its advance to the host.
"""
from __future__ import annotations

from .decode import ParallelDraft
from .graphdraft import GraphTree
from .tree import TreeDraft

SHORT = "graph-tree-best31-flex-shared"
LONG = "graph-tree-best31-d23-flex-shared"
POLICY = "graph-tree-best31-adaptive23-flex-shared"


def choose(previous):
    if previous is None:
        return 15
    if type(previous) is not int or not 1 <= previous <= 24:
        raise ValueError("Expected an advance of one to 24 tokens")
    return 23 if previous >= 16 else 15


def schedule(advances):
    """The first call uses 15. The next shape depends only on the preceding step."""
    previous = None
    result = []
    for n in advances:
        d = choose(previous)
        if type(n) is not int or not 1 <= n <= d+1:
            raise ValueError("An advance exceeds the active draft length")
        result.append(d)
        previous = n
    return result


class AdaptiveDepth:
    """Give both captured shapes the same committed prefix without copying it."""

    generate_tree = TreeDraft.generate_tree
    collect = ParallelDraft.collect
    policy = POLICY

    def __init__(self, weights, target, capacity, *, capture):
        self.small = GraphTree(weights, "dspine", SHORT, target, capacity)
        self.large = GraphTree(weights, "dspine", LONG, target, capacity)
        self.model = self.small.model
        # The larger scratch suffix fits either shape. Graph replay overwrites
        # all scratch rows it reads. The visible bank ends at capacity.
        self.small.bank = self.large.bank
        if capture:
            self.small.capture()
            self.large.capture()

    def begin(self, tokens, output, positions, prefix_size):
        self.small.begin(tokens, output, positions, prefix_size)
        self.slices = self.small.slices
        self.cursor = self.small.cursor
        self.depths = []

    def propose(self, tokens, start):
        if len(self.slices) != 1:
            raise ValueError("Provide exactly the newly committed states")
        count = start-self.cursor
        if self.depths and count > self.depths[-1]+1:
            raise ValueError("Missing states between two verification rounds")
        d = choose(count if self.depths else None)
        active = self.large if d == 23 else self.small
        active.cursor, active.slices = self.cursor, self.slices
        block, reused = active.propose(tokens, start)
        self.refiner = active.refiner
        self.cursor = active.cursor
        self.depths.append(d)
        return block, reused
