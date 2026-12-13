"""Carry only accepted states and their raw Qwen scores through live generation."""
from __future__ import annotations

from .compact import CompactDraft
from .compact_graph import CapturedCompact
from .mtp_tree import MarkovTree
from .score_memory import ScoreMemory
from .score_readout import CachedScores
from .tree import TreeDraft


class ScoreHistory:
    """Apply the same path selection to the three taps, last state and logits."""

    def collect(self, output, n):
        self.collect_path(output, n, lambda x: x[:, :n])

    def collect_path(self, output, n, take):
        c = self.model.c
        layers = (*(i+1 for i in c.taps), -1)
        if n <= 0 or len(output.hidden_states) <= 2 + max(c.taps):
            raise ValueError("Expected a separate last Qwen state and nonempty accepted path")
        states = [take(output.hidden_states[i])[0, -c.window:] for i in layers]
        if self.cache is not None:
            if self.raw is None:
                # The ordinary prefill returns only the last logit. Recompute
                # the retained prompt window inside the timed request.
                self.cache.start(states[-1])
            else:
                self.cache.append(states[-1], take(output.logits)[0, -c.window:])
        self.append_window(states, n, len(layers))


class EagerScores(ScoreHistory, CompactDraft):
    cache = None

    def __init__(self, model, target):
        super().__init__(model, target, "fresh")
        if not isinstance(model, ScoreMemory) or model.training:
            raise ValueError("Use an evaluation checkpoint from the history trial")


class GraphScores(ScoreHistory, CapturedCompact):
    def __init__(self, model, target, *, cached=False, projection=None):
        super().__init__(model, target, "graph-7")
        if not isinstance(model, ScoreMemory):
            raise ValueError("Require a trained history model")
        self.views.append(self.views[0].new_zeros(self.views[0].shape))
        if cached:
            if projection is None:
                self.readout = CachedScores(model, self.head)
            else:
                self.readout = projection.new_history(model, self.head)
        elif projection is not None:
            raise ValueError("Only the cached implementation shares a folded matrix")
        self.cache = self.readout


class TreeScores(GraphScores):
    generate_tree = TreeDraft.generate_tree

    def __init__(self, model, target, width, **kwargs):
        if width not in (15, 31):
            raise ValueError("Unregistered tree width")
        super().__init__(model, target, **kwargs)
        self.refiner = MarkovTree("best", width)
        self.policy = f"graph-tree-best-d7-w{width}-flex-shared"
