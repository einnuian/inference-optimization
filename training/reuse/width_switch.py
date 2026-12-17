"""Change the tree size without moving an in-flight DSpine history."""
from __future__ import annotations

import torch

from .best import audit
from .graphdraft import GraphTree
from .tree import Proposal

WIDTHS = (8, 16, 32, 48, 64)
DEEP = "graph-tree-best31-d31-first31-flex-shared"


def options(live):
    if type(live) is not int or not 1 <= live <= 4:
        raise ValueError("Use one to four live requests")
    return tuple(k for k in WIDTHS if k*live <= 128)


class Switch:
    """Each owner has one bank. Every width proposes from exactly 31 score grids."""
    def __init__(self, parts, net, capacity, *, capture=True):
        self.model = parts[0]
        self.graphs = {}
        self.cursor = None
        for w in WIDTHS:
            label = DEEP if w <= 32 else f"graph-tree-best{w-1}-d31-flex-shared"
            draft = GraphTree(parts, "dspine", label, net, capacity)
            if w < 32:
                draft.refiner = Proposal(parts[1], "tree-best31-flex", nodes=w-1)
            if draft.window != 32 or draft.width != 32:
                raise ValueError("All widths must share the same DSpine history layout")
            if self.graphs:
                draft.bank = self.graphs[8].bank
            self.graphs[w] = draft
            if capture:
                draft.capture()

    def begin(self, tokens, output, positions, prefix_size):
        draft = self.graphs[32]
        draft.begin(tokens, output, positions, prefix_size)
        self.slices = draft.slices
        self.cursor = draft.cursor
        self.width = None

    def propose(self, tokens, start):
        if self.cursor is None or self.width not in self.graphs or len(self.slices) != 1:
            raise ValueError("Supply a request history and exactly one width")
        draft = self.graphs[self.width]
        draft.cursor = self.cursor
        draft.slices = self.slices
        result, reused = draft.propose(tokens, start)
        if reused or result.ids.shape != (1, self.width-1) or draft.cursor != start:
            raise ValueError("Unexpected number of tokens or incorrect DSpine history")
        self.cursor = draft.cursor
        self.refiner = draft.refiner
        self.width = None
        return result, reused


@torch.inference_mode()
def qualify(draft, tokens, output, positions, n):
    """Run every graph at the same real prompt and check all search prefixes."""
    baseline = None
    for width in reversed(WIDTHS):
        draft.begin(tokens, output, positions, n)
        draft.width = width
        block, _ = draft.propose(tokens, n)
        c, grid = draft.refiner.last_grid
        tree = draft.refiner.tree
        audit(tree, grid.float().log_softmax(-1))
        if not torch.equal(tree.tokens(c), block.ids):
            raise ValueError("Search path inconsistent with draft candidates")
        values = (c, grid, block.ids, tree.lane, tree.parent, tree.depth, tree.visible)
        if baseline is None:
            baseline = tuple(x.clone() for x in values)
        else:
            for i, (x, full) in enumerate(zip(values, baseline, strict=True)):
                expected = full if i < 2 else full[:, :width-1] if i != 6 else full[:, :width-1, :width-1]
                if not torch.equal(x, expected):
                    raise ValueError(f"Changed grid or proposal at width {width}, component {i}")
    return list(WIDTHS)
