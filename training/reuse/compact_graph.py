"""Static input buffers for the compact model's history and learned positions."""
from __future__ import annotations

import torch

from .compact import CompactDraft
from .decode import Block, decode_head
from .mtp_tree import MarkovTree, MTP_TREES
from .tree import TreeDraft


class StaticCompact(CompactDraft):
    def __init__(self, model, target, policy, refiner):
        super().__init__(model, target, policy)
        c = model.c
        if model.training:
            raise ValueError("Expected an evaluation model")
        self.refiner = refiner
        weight = model.features.weight
        self.views = [weight.new_zeros((c.window, c.target)) for _ in c.taps]
        self.anchor = torch.zeros(1, dtype=torch.long, device=weight.device)
        self.length = torch.full_like(self.anchor, c.window)
        self.graph = None
        self.readout = None

    def forward(self):
        memory = self.model.memory(self.views)
        embedding = self.embed(self.anchor)
        if self.readout is None:
            base = self.logits(self.model(memory, self.length, embedding))
        else:
            base = self.readout.inputs(memory, self.length, embedding)
        if self.refiner is None:
            return decode_head(self, base, self.anchor)
        return self.refiner.select(self.markov_head, base, self.anchor)

    @torch.inference_mode()
    def capture(self):
        if self.graph is not None or not self.anchor.is_cuda:
            raise ValueError("Record exactly one CUDA graph per runtime")
        worker = torch.cuda.Stream()
        worker.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(worker):
            for _ in range(2):
                self.forward()
            worker.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=worker):
                self.output = self.forward()
        torch.cuda.current_stream().wait_stream(worker)

    def propose(self, tokens, start):
        if self.committed != start or self.raw is None:
            raise ValueError("Missing compact history")
        n = len(self.raw[0])
        if n != min(start, self.model.c.window):
            raise ValueError("Wrong history length")
        for dst, source in zip(self.views, self.raw):
            dst[:n].copy_(source)
        self.length.fill_(n)
        self.anchor.copy_(tokens[:, start])
        if self.graph is None:
            ids = self.forward()
        else:
            self.graph.replay()
            ids = self.output
        return Block(ids, None), False

    def update(self, output, block, proposal, target_ids, n, committed):
        self.collect(output, n)


class CapturedCompact(StaticCompact):
    def __init__(self, model, target, policy):
        if model.c.slots != 7 or policy not in ("graph-7", *MTP_TREES):
            raise ValueError("Expected a seven-slot evaluation model")
        refiner = MarkovTree(*MTP_TREES[policy]) if policy in MTP_TREES else None
        super().__init__(model, target, policy, refiner)


class CapturedTree(CapturedCompact):
    generate_tree = TreeDraft.generate_tree
