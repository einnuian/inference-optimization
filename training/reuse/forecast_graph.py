"""Run a full first DSpine proposal and change only the following output projections."""
from __future__ import annotations

from .adaptive_depth import LONG
from .decode import ParallelDraft
from .forecast_vocab import CONTEXT, RESERVE
from .graphdraft import GraphTree
from .narrow import ranked_columns
from .packed_head import PackedHead
from .tree import TreeDraft


class VocabularyPass(GraphTree):
    """Keep the exact graph outputs available for out-of-band qualification."""

    def forward(self):
        h, stash = self.hidden()
        self.last_hidden = h[0, 1:]
        if self.pack is None:
            self.last_scores = self.head(h[:, 1:])[0]
            return self.refiner.select(self.last_scores, stash, self.noise)
        self.last_scores = self.pack.project(self.last_hidden)
        local = ranked_columns(self.last_scores, self.pack.ids)
        candidates = self.pack.ids[local].sort(-1).values
        return self.refiner.select_candidates(candidates, stash, self.noise)


class RequestVocabulary:
    """Two captured shapes share weights and committed states. One owns each call."""

    generate_tree = TreeDraft.generate_tree
    collect = ParallelDraft.collect

    def __init__(self, parts, target, capacity, order, size, rule, *, capture,
                 reserve=RESERVE, context=CONTEXT):
        self.rule, self.size = rule, size
        self.policy = f"graph-tree-best31-d23-{rule}-{size}-flex-shared"
        self.reduced = VocabularyPass(parts, "dspine", LONG, target, capacity)
        self.model = self.reduced.model
        weight = self.reduced.head.weight
        self.pack = self.reduced.pack = PackedHead(weight, order, size, rule, reserve=reserve, context=context)
        self.first = None
        if rule != "fixed":
            self.first = VocabularyPass(parts, "dspine", LONG, target, capacity)
            self.first.pack = None
            self.first.bank = self.reduced.bank
            if capture:
                self.first.capture()
        if capture:
            self.reduced.capture()

    def begin(self, tokens, output, positions, prefix_size):
        self.pack.reset()
        self.reduced.begin(tokens, output, positions, prefix_size)
        self.cursor, self.slices = self.reduced.cursor, self.reduced.slices
        self.rounds = self.full_calls = 0

    def propose(self, tokens, start):
        if (len(self.slices) != 1 or not 1 <= start-self.cursor <= self.reduced.window
                or tokens.ndim != 2 or tokens.shape[0] != 1 or not start < tokens.size(1)):
            raise ValueError("Expected a contiguous prefix through the confirmed anchor")
        full = self.rounds == 0 and self.first is not None
        if self.pack.ready == full:
            raise ValueError("Inconsistent request vocabulary")
        active = self.first if full else self.reduced
        active.cursor, active.slices = self.cursor, self.slices
        block, used = active.propose(tokens, start)
        if full:
            self.pack.freeze(active.last_scores, tokens[0, :start+1])
            self.full_calls += 1
        self.cursor, self.refiner = active.cursor, active.refiner
        self.rounds += 1
        return block, used
