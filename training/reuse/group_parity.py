"""Compare vocabulary projections at the same private DSpine histories and anchors."""
from __future__ import annotations

from copy import copy

import torch

from .draft_group import project
from .draft_replay import Group


# The independent implementation uses the released linear layer. The next
# two variants differ only in the number of calls to the projection kernel.
NAMES = {"serial4": "serial4", "chain4": "chain4", "tree4": "tree4",
         "individual": "tree4", "shared": "tree4"}


def compare(ref, other, left, right):
    delta = (ref.float()-other.float()).abs()
    if not torch.isfinite(delta).all():
        raise ValueError("Nonfinite projected vocabulary")
    (a, x, p), (b, y, q) = left, right
    structure = all(torch.equal(getattr(x, f), getattr(y, f))
                    for f in ("lane", "depth", "visible", "parent"))
    return dict(scores=delta.numel(), different=int(torch.count_nonzero(delta)),
                max_error=float(delta.max()), mean_error=float(delta.mean()),
                same_top16_rows=int((p == q).all(-1).sum()),
                same_first_choice=int((ref.argmax(-1) == other.argmax(-1)).sum()),
                same_ids=int(torch.equal(a, b)), same_structure=int(structure),
                same_tree=int(structure and torch.equal(a, b)))


class Observe(Group):
    """Measure both paths on the history produced by the shared projection."""

    def __init__(self, states, *, fixed=False):
        super().__init__(states, shared=True, fixed=fixed)
        self.rows = []
        self.calls = 0

    def replay(self, key):
        self.calls += 1
        drafts = self.replicas(key)
        states, stashes = zip(*(d.hidden() for d in drafts), strict=True)
        head = drafts[0].head
        control = project(states, head, shared=False, fixed=self.fixed)
        together = project(states, head, shared=True, fixed=self.fixed)
        outputs = []
        for j, d, stash, first, second in zip(key, drafts, stashes, control, together, strict=True):
            def propose(scores):
                ranker = copy(d.refiner)
                ids = ranker.select(scores, stash, d.noise)
                return ids, ranker.tree, ranker.last_grid[0]
            single = propose(first)
            combined = propose(second)
            stats = compare(first, second, single, combined)
            self.rows.append(dict(call=self.calls, owner=j, active=len(key),
                                  prefix=int(d.previous+d.count), **stats))
            outputs.append(combined[:2])
        return tuple(outputs)
