"""Separate the cost of scoring longer proposals from the value of using them."""
from __future__ import annotations

import torch

from .best import audit, search_tree
from .compact_graph import StaticCompact
from .history_benchmark import explicit
from .horizons import mask
from .mtp_tree import propose
from .tree import TreeDraft

ARMS = {"parent": (7, 7), "seven": (7, 7), "cropped": (7, 7), "limited": (15, 7), "fifteen": (15, 15)}
MODES = ("chain", "tree")


def validate(model, arm):
    width, depth = ARMS[arm]
    if model.c.slots != width:
        raise ValueError("Wrong model width")
    rule = getattr(model, "slot_visibility", None)
    if width == 15 and (rule is None or not torch.equal(rule.cpu(), mask(15, model.c.window))):
        raise ValueError("The long model must protect the first seven positions")
    if width == 7 and rule is not None:
        raise ValueError("Unexpected visibility for the shorter control")
    return depth


class Chain(StaticCompact):
    def __init__(self, model, target, arm):
        self.width = model.c.slots+1
        self.depth = validate(model, arm)
        if arm == "limited":
            # Compute the full chain. Keep 16 physical verification rows in both arms.
            self.verify_rows = self.width
        super().__init__(model, target, f"graph-{arm}-chain", None)

    def forward(self):
        return super().forward()[:, :self.depth]


class Search:
    def __init__(self, depth):
        self.depth = depth

    def select(self, head, scores, anchor):
        self.grid = propose(head, scores, anchor, "recursive")
        self.tree = search_tree(self.grid.scores[:, :self.depth], 31)
        return self.tree.tokens(self.grid.candidates)


class Tree(StaticCompact):
    generate_tree = TreeDraft.generate_tree

    def __init__(self, model, target, arm):
        depth = validate(model, arm)
        super().__init__(model, target, f"graph-{arm}-flex-shared", Search(depth))


def methods(models, target, *, capture):
    if set(models) != {"parent", "seven", "cropped", "fifteen"}:
        raise ValueError("Supply the parent, both continuations and the cropped control")
    result = {}
    for arm in ARMS:
        model = models["fifteen" if arm == "limited" else arm]
        for mode, cls in zip(MODES, (Chain, Tree), strict=True):
            draft = cls(model, target, arm)
            if capture:
                draft.capture()
            result[arm+"/"+mode] = draft
    return result


def check(drafts, tokens, output, n):
    """Compare the full predictions at identical prefixes before truncation."""
    items, grids = {}, {}
    for name, draft in drafts.items():
        arm, mode = name.split("/")
        draft.begin(tokens, output, None, n)
        proposal, reused = draft.propose(tokens, n)
        width, depth = ARMS[arm]
        if reused or proposal.ids.shape != (1, 31 if mode == "tree" else depth):
            raise ValueError("Bad chain or tree size")
        if mode == "tree":
            grid = draft.refiner.grid
            if grid.scores.shape != (1, width, 16, 16) or not torch.isfinite(grid.scores).all():
                raise ValueError("Invalid transition scores")
            actual = draft.refiner.tree
            expected = audit(actual, grid.scores[:, :depth].float().log_softmax(-1))
            if not torch.equal(expected.tokens(grid.candidates.cpu()), proposal.ids.cpu()):
                raise ArithmeticError("Different tree token IDs")
            explicit(proposal.ids, actual)
            grids[arm] = grid
        items[name] = proposal.ids.clone()
    a, b = grids["fifteen"], grids["limited"]
    if not (torch.equal(a.candidates, b.candidates) and torch.equal(a.scores, b.scores)
            and torch.equal(items["limited/chain"], items["fifteen/chain"][:, :7])):
        raise ArithmeticError("The depth controls must compute identical long predictions")
    return dict(crop_changed=int((items["cropped/chain"] != items["limited/chain"]).sum()),
                changed_slots=int((items["seven/chain"] != items["limited/chain"]).sum()),
                full_tree_depth=int(drafts["fifteen/tree"].refiner.tree.depth.max()))
