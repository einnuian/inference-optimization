"""Share the vocabulary projection across Compact requests with private histories."""
from __future__ import annotations

from copy import copy

import torch

from .compact import Compact, Config, Transition
from .compact_graph import CapturedTree
from .draft_replay import subsets
from .history_benchmark import ORIGINAL
from .mtp_tree import MarkovTree
from .verified_arms import TREE


class CompactOwner(CapturedTree):
    """Expose the committed Compact prefix to the packet verifier."""

    def __init__(self, model, target):
        super().__init__(model, target, ORIGINAL)
        self.refiner, self.policy = MarkovTree("best", 31), TREE

    @property
    def cursor(self):
        return self.committed

    def check(self, tokens, start):
        c = self.model.c
        if (type(start) is not int or tokens.ndim != 2 or tokens.shape[0] != 1
                or not 0 < start < tokens.size(1) or tokens.dtype != torch.long
                or tokens.device != self.anchor.device or getattr(self, "committed", None) != start
                or self.raw is None or len(self.raw) != len(c.taps)
                or any(x.shape != (min(start, c.window), c.target) or x.device != v.device
                       or x.dtype != v.dtype for x, v in zip(self.raw, self.views, strict=True))):
            raise ValueError("Expected the committed Compact window and its next anchor")

    def stage(self, tokens, start):
        n = min(start, self.model.c.window)
        for view, source in zip(self.views, self.raw, strict=True):
            view[:n].copy_(source)
        self.length.fill_(n)
        self.anchor.copy_(tokens[:, start])


class GroupedCompact:
    """Capture one projection for each active subset of two through four owners."""

    def __init__(self, states, *, fixed=True):
        if len(states) != 4 or any(type(d) is not CompactOwner for d in states):
            raise ValueError("Supply four private Compact owners")
        first = states[0]
        model, embed, head = first.model, first.embed, first.head
        weight = head.weight
        c = model.c
        buffers = [t for d in states for t in (d.anchor, d.length, *d.views)]
        if (type(model) is not Compact or hasattr(model, "transition") or hasattr(model, "slot_visibility")
                or c.slots != 7 or weight.shape != (c.vocab, c.target) or embed.weight.shape != weight.shape
                or head.bias is not None or weight.is_cuda != fixed
                or fixed and (c != Config() or weight.dtype != torch.bfloat16)
                or any(m.training or any(p.requires_grad or p.device != weight.device or p.dtype != weight.dtype
                                         for p in m.parameters()) for m in (model, embed, head))
                or any(t.device != weight.device for t in buffers)
                or len({t.untyped_storage().data_ptr() for t in buffers}) != len(buffers)
                or len({id(d.refiner) for d in states}) != 4
                or any(d.model is not model or d.head is not head or d.embed is not embed
                       or d.readout is not None or d.policy != TREE or hasattr(d, "rewrite_tree")
                       or type(d.markov_head) is not Transition or d.markov_head.model is not model
                       or d.markov_head.embed is not embed or type(d.refiner) is not MarkovTree
                       or (d.refiner.mode, d.refiner.rows, d.refiner.divisor) != ("best", 31, 1.)
                       for d in states)):
            raise ValueError("Use frozen Compact and Qwen weights with private seven-slot, 31-node trees")
        self.states = tuple(states)
        self.fixed = fixed
        self.graphs = {}

    @staticmethod
    def _validate(key):
        if (not key or any(type(i) is not int or not 0 <= i < 4 for i in key)
                or key != tuple(sorted(set(key)))):
            raise ValueError("Expected distinct owners in ascending order")

    @torch.inference_mode()
    def forward(self, key):
        self._validate(key)
        # Each select() binds a new tree and grid. Keep the singleton graph's bindings intact.
        copies = []
        for i in key:
            d = copy(self.states[i])
            d.refiner = copy(d.refiner)
            copies.append(d)
        if len(copies) == 1:
            one, = copies
            return ((one.forward(), one.refiner.tree),)
        rows = [d.model(d.model.memory(d.views), d.length, d.embed(d.anchor)).flatten(0, 1)
                for d in copies]
        scores = copies[0].head(torch.cat(rows, dim=0)).split(7, dim=0)
        return tuple((d.refiner.select(d.markov_head, s.unsqueeze(0), d.anchor), d.refiner.tree)
                     for d, s in zip(copies, scores, strict=True))

    @torch.inference_mode()
    def capture(self):
        if not self.fixed or self.graphs or any(d.graph is None for d in self.states):
            raise RuntimeError("Capture all four singleton graphs before capturing groups once")
        worker = torch.cuda.Stream()
        worker.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(worker):
            for key in subsets():
                if len(key) == 1:
                    continue
                for _ in range(2):
                    self.forward(key)
                worker.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=worker):
                    result = self.forward(key)
                self.graphs[key] = graph, result
        torch.cuda.current_stream().wait_stream(worker)

    def replay(self, key):
        self._validate(key)
        if not self.fixed:
            return self.forward(key)
        if len(key) == 1:
            one = self.states[key[0]]
            if one.graph is None:
                raise RuntimeError("Capture the singleton graph before replay")
            one.graph.replay()
            return ((one.output, one.refiner.tree),)
        if key not in self.graphs:
            raise RuntimeError("Capture the active Compact group before replay")
        graph, result = self.graphs[key]
        graph.replay()
        return result

    @torch.inference_mode()
    def __call__(self, active):
        key = tuple(r.owner for r in active)
        self._validate(key)
        if (any(self.states[r.owner] is not r.draft for r in active)
                or self.fixed and len(self.graphs) != 11):
            raise ValueError("Unknown owner or incomplete Compact capture")
        positions = [r.cache.get_seq_length() for r in active]
        for r, n in zip(active, positions, strict=True):
            r.draft.check(r.buffer, n)
        if len(key) == 1:
            r, = active
            block, _ = r.draft.propose(r.buffer, positions[0])
            return ((block.ids, r.draft.refiner.tree),)
        for r, n in zip(active, positions, strict=True):
            r.draft.stage(r.buffer, n)
        return self.replay(key)
