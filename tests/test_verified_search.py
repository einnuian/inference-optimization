"""Check path selection, real chain lengths, cache cropping and padded rows."""
from collections import Counter
from itertools import product
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest

import torch

from test_greedy_reuse import Cache, MiniTarget
from test_temperature import Target, Toy, bridge
from training.reuse.best import audit, four_reference, reference
from training.reuse.decode import Block, generate
from training.reuse.graphdraft import FRONTIER, GRID_CHAIN, HORIZONS, prepare
from training.reuse.pilot import replay
from training.reuse.static import StaticQwen


class Linear:
    def __init__(self, n, pad, miss):
        self.width, self.verify_rows, self.miss = n+1, pad, miss

    def begin(self, tokens, output, positions, prefix_size):
        self.start = prefix_size

    def propose(self, tokens, start):
        assert start == self.start
        ids = (tokens[:, start:start+1]+torch.arange(1, self.width)) % 5
        if self.miss < self.width-1:
            ids[:, self.miss] = 6
        return Block(ids, None), False

    def update(self, output, block, guesses, truth, n, committed):
        assert len(truth) == self.width
        self.start += n


def lazy(grid):
    """Independently simulate the eligibility counters used by the GPU."""
    edges = {(0, j): (v, 1) for j, v in enumerate(grid[0, 0])}
    levels, children = Counter(), Counter()
    result = []
    for _ in range(31):
        p, k = min(edges, key=lambda pair: (-float(edges[pair][0]), pair))
        mass, d = edges.pop((p, k))
        result.append((p, k, d))
        children[p] += 1
        if children[p] == 4:
            edges = {edge: x for edge, x in edges.items() if edge[0] != p}
        levels[d] += 1
        if d < len(grid) and levels[d] <= 4:
            for lane, score in enumerate(grid[d, k]):
                edges[len(result), lane] = mass + score, d+1
    return result


class VerifiedSearch(unittest.TestCase):
    def test_lazy_pruning_agrees_with_four_by_four_breadth_first(self):
        torch.manual_seed(742)
        for d in (7, *HORIZONS):
            table = torch.randn(5, d, 16, 16)
            table[0].zero_()
            table[1].round_()
            table[2].mul_(50)
            logp = table.log_softmax(-1)
            tree = four_reference(logp)
            for b, scores in enumerate(logp):
                seen = list(zip(tree.parent[b].tolist(), tree.lane[b].tolist(), tree.depth[b].tolist()))
                self.assertEqual(seen, lazy(scores))
                for i, (p, _, depth) in enumerate(seen):
                    self.assertLessEqual(p, i)
                    self.assertEqual(tree.visible[b, i].sum().item(), depth)
                    if p:
                        self.assertTrue(tree.visible[b, i, p-1])
            self.assertEqual((tree.parent[0] == 0).sum().item(), 4)
            self.assertEqual((reference(logp[:1], 31).parent[0] == 0).sum().item(), 16)

    @torch.inference_mode()
    def test_identical_transition_grids_over_a_realized_prefix(self):
        torch.manual_seed(91)
        net = Target(Toy().eval())
        net.capacity = 192
        seq = torch.randint(0, 40, (1, 157))
        for d, chain, beam, best in zip(HORIZONS, GRID_CHAIN, FRONTIER, (
                "graph-tree-best31-flex-shared", "graph-tree-best31-d23-flex-shared",
                "graph-tree-best31-d31-first31-flex-shared"), strict=True):
            graphs = prepare((net.model, bridge(net.model)), "dspine", (chain, beam, best), net, capture=False)
            prev = 0
            for start in (51, 52, 52+d+1, 52+d+2):
                outputs = {}
                for name, g in graphs.items():
                    self.assertEqual(g.width, d+1)
                    if prev:
                        g.collect(net(seq[:, prev:start]), start-prev)
                    else:
                        g.begin(seq, net(seq[:, :start]), None, start)
                    block, _ = g.propose(seq, start)
                    outputs[name] = g.refiner.last_grid
                    cand, grid = outputs[name]
                    if name == chain:
                        lane = 0
                        ids = []
                        for i in range(d):
                            lane = grid[0, i, lane].argmax().item()
                            ids.append(cand[0, i, lane].item())
                        self.assertEqual(block.ids[0].tolist(), ids)
                    else:
                        tree = audit(g.refiner.tree, grid.log_softmax(-1), four=name == beam)
                        self.assertTrue(torch.equal(block.ids, tree.tokens(cand)))
                        for a, b in zip(outputs[chain], outputs[name]):
                            self.assertTrue(torch.equal(a, b))
                prev = start

    def test_chain_padding_does_not_change_corrections_or_final_short_round(self):
        fake = {"transformers": NS(DynamicCache=Cache)}
        target, prompt = MiniTarget(), torch.tensor([[3, 0]])
        with patch.dict(sys.modules, fake):
            for d, eos, cap in product(HORIZONS, (set(), {4}), (1, 4, 27, 86)):
                gold, _ = generate(target, prompt, None, cap, eos)
                for miss in (0, 1, d-1, d):
                    calls = []
                    for pad in (0, 32):
                        ids, events = generate(target, prompt, Linear(d, pad, miss), cap, eos, audit=True)
                        replay(events, ids, eos, cap)
                        self.assertEqual(gold, ids)
                        calls.append(events)
                    self.assertEqual(*calls)

    def test_ordered_widths(self):
        for n in range(1, 66):
            self.assertEqual(StaticQwen.supports_width(NS(ordered=True), n), n <= 16 or n in (24, 32))
            self.assertEqual(StaticQwen.supports_width(NS(ordered=False), n), n <= 16)
