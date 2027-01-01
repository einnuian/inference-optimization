"""Bind each grouped projection to private histories across refill and graph replay."""
from __future__ import annotations

from copy import copy
from itertools import combinations

import torch

from .draft_group import paired
from .slot_decode import SHORT


def subsets():
    for n in range(1, 5):
        yield from combinations(range(4), n)


class Group:
    """Keep each captured tree alive and reuse only the selected owners' storage."""

    policy = SHORT

    def __init__(self, states, *, shared, fixed):
        if (len(states) != 4 or len(set(map(id, states))) != 4
                or any(d.policy != self.policy or d.pos.is_cuda != fixed or d.capacity != states[0].capacity
                       or d.pos.device != states[0].pos.device or d.model is not states[0].model
                       or d.head is not states[0].head for d in states)):
            raise ValueError("Supply four private DSpine states on one device")
        self.states = tuple(states)
        self.shared = shared
        self.fixed = fixed
        self.graphs = {}

    def replicas(self, key):
        result = []
        for i in key:
            # stage() and the projection share tensor addresses with the independent
            # graphs. select() writes a different tree for each captured graph.
            original = self.states[i]
            draft = copy(original)
            draft.refiner = copy(original.refiner)
            result.append(draft)
        return result

    def forward(self, copies):
        ids = paired(copies, shared=self.shared, fixed=self.fixed)
        return tuple((tokens, d.refiner.tree) for tokens, d in zip(ids, copies, strict=True))

    @torch.inference_mode()
    def capture(self):
        if not self.fixed or self.graphs:
            raise RuntimeError("Capture the complete set of GPU groups once")
        worker = torch.cuda.Stream()
        worker.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(worker):
            for d in self.states:
                d.previous.zero_()
                d.count.fill_(d.window)
            for key in subsets():
                copies = self.replicas(key)
                for _ in range(2):
                    self.forward(copies)
                worker.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=worker):
                    result = self.forward(copies)
                self.graphs[key] = graph, result
        torch.cuda.current_stream().wait_stream(worker)

    def replay(self, key):
        if not self.fixed:
            return self.forward(self.replicas(key))
        graph, result = self.graphs[key]
        graph.replay()
        return result

    @torch.inference_mode()
    def __call__(self, active):
        key = tuple(r.owner for r in active)
        if (not key or key != tuple(sorted(set(key))) or key[0] < 0 or key[-1] >= 4
                or self.fixed and key not in self.graphs
                or any(self.states[r.owner] is not r.draft for r in active)):
            raise ValueError("Unknown, reordered or unprepared request owners")
        positions = [r.cache.get_seq_length() for r in active]
        for r, n in zip(active, positions, strict=True):
            r.draft.stage(r.buffer, n)
        out = self.replay(key)
        for r, n in zip(active, positions, strict=True):
            r.draft.cursor = n
        return out
