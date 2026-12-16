"""Exercise real Compact forward passes with three different prediction heads."""
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from test_compact_graph import FakeTarget
from test_greedy_reuse import Cache, MiniTarget
from test_verified_search import Linear
from training.reuse.compact import Compact, CompactDraft, Config
from training.reuse.continuation import Continuation
from training.reuse.decode import generate
from training.reuse.horizon_graph import ARMS, Chain, Tree, check, methods
from training.reuse.horizons import resize
from training.reuse.pilot import replay
from training.reuse.tree import TreeQwen, audit_tree


class CommittingTarget(FakeTarget):
    commit = TreeQwen.commit


class HorizonGraph(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1507)
        self.cfg = Config(target=16, vocab=79, taps=(0, 1), window=6, slots=7,
                          width=16, ffn=32, heads=2, layers=1, rank=8)
        self.net = CommittingTarget()

    @torch.inference_mode()
    def test_all_candidates_against_reference(self):
        for base in (Compact(self.cfg), Continuation("same-row", self.cfg), Continuation("adapter", self.cfg)):
            base.eval()
            if hasattr(base, "gate"):
                base.gate.weight.normal_()
            long = resize(base, 15)
            long.positions[:7].add_(.25)
            models = dict(parent=base, seven=resize(base, 7), fifteen=long, cropped=resize(long, 7))
            drafts = methods(models, self.net, capture=False)
            self.assertEqual(len(drafts), 10)
            tokens = torch.randint(79, (1, 44))
            for n in (1, 16, 5):
                out = self.net(tokens[:, :n], None, self.net.make_cache())
                result = check(drafts, tokens, out, n)
                self.assertLessEqual(result["full_tree_depth"], 15)
                for arm, (width, depth) in ARMS.items():
                    chain = drafts[arm+"/chain"]
                    fresh = CompactDraft(chain.model, self.net, "fresh")
                    fresh.begin(tokens, out, None, n)
                    ids = fresh.propose(tokens, n)[0].ids
                    self.assertEqual(ids.size(1), width)
                    self.assertTrue(torch.equal(ids[:, :depth], chain.propose(tokens, n)[0].ids))
                    self.assertLessEqual(int(drafts[arm+"/tree"].refiner.tree.depth.max()), depth)
            self.assertEqual(drafts["limited/chain"].verify_rows, 16)
            self.assertIs(drafts["limited/tree"].model, drafts["fifteen/chain"].model)
            for arm in ARMS:
                tree = drafts[arm+"/tree"]
                ids, events = tree.generate_tree(self.net, tokens[:, :5], 40, set(), audit=True)
                audit_tree(events, ids, set(), 40)

    def test_guards(self):
        base = Compact(self.cfg).eval()
        with self.assertRaises(ValueError):
            Chain(base, self.net, "limited")
        with self.assertRaises(ValueError):
            Tree(resize(base, 15, nested=False), self.net, "fifteen")
        with self.assertRaises(ValueError):
            Chain(resize(base, 15).train(), self.net, "fifteen")

    def test_sixteen_rows_use_only_the_first_seven_guesses(self):
        target, prompt = MiniTarget(), torch.tensor([[3, 0]])
        with patch.dict(sys.modules, {"transformers": NS(DynamicCache=Cache)}):
            for miss in range(8):
                x = generate(target, prompt, Linear(7, 0, miss), 59, set(), audit=True)
                y = generate(target, prompt, Linear(7, 16, miss), 59, set(), audit=True)
                self.assertEqual(x, y)
                replay(y[1], y[0], set(), 59)
            with self.assertRaises(ValueError):
                generate(target, prompt, Linear(23, 16, 1), 59, set())
