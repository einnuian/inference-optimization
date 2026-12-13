"""A folded tree may change choices without ever changing the recorded answer."""
from copy import deepcopy
import unittest

import torch

from training.reuse.compact import Compact, CompactDraft
from training.reuse.folded import Folded
from training.reuse.fold_probe import compare, replay

try:
    from test_compact import TOY, Frozen
except ImportError:
    from .test_compact import TOY, Frozen


class FoldProbeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(509)
        net = Frozen().eval().double()
        model = Compact(TOY).eval().double().requires_grad_(False)
        self.draft = CompactDraft(model, net, "fresh")
        self.folded = Folded(model, net.head)
        self.token = torch.tensor([3])
        self.frame = dict(id="example", previous=self.token,
                          memory=[torch.randn(2, TOY.target).double() for _ in TOY.taps])
        self.memory = model.memory(self.frame["memory"])
        self.args = self.memory, torch.tensor([2]), self.draft.embed(self.token), self.token
        _, (chain, tree), _ = compare(self.draft, self.folded, *self.args)
        self.frame["greedy"] = chain[:4]
        self.reached = max(j for j in range(5) if not j or tuple(chain[:j]) in tree)
        self.row = dict(id="example", panel="additional", length=4, group="one",
                        models={"prefix-2304": {"hits": 4}})

    def test_equal_inputs_and_short_answer(self):
        result, = replay(self.draft, self.folded, [self.frame], [self.row])
        for method in ("direct", "folded"):
            self.assertEqual(result[method+"_chain"], 4)
            # A fixed-size tree can spend its rows on branches before the end
            # of the dense chain, even when that entire chain is correct.
            self.assertEqual(result[method+"_tree"], self.reached)
            self.assertEqual(result[method+"_keep"], 4)
            self.assertGreaterEqual(result[method+"_displaced"], 4-self.reached)
        self.assertEqual((result["slots_same"], result["common_paths"]), (7, 31))
        self.assertLess(result["max_error"], 1e-12)

    def test_large_error_is_measured(self):
        self.folded.weight.neg_()
        result, = replay(self.draft, self.folded, [self.frame], [self.row])
        self.assertEqual(result["chain_same"], 0)
        self.assertLess(result["folded_chain"], 4)
        self.assertLess(result["common_paths"], 31)
        self.assertGreater(result["max_error"], .1)
        self.folded.weight.fill_(float("nan"))
        with self.assertRaises(ValueError):
            compare(self.draft, self.folded, *self.args)

    def test_rejects_unpaired_data(self):
        with self.assertRaises(ValueError):
            compare(self.draft, deepcopy(self.folded), *self.args)
        with self.assertRaises(ValueError):
            replay(self.draft, self.folded, [self.frame]*2, [self.row]*2)
        for key, changed in [("id", "other"), ("length", 3), ("models", {"prefix-2304": {"hits": 3}})]:
            with self.assertRaises(ValueError):
                replay(self.draft, self.folded, [self.frame], [{**self.row, key: changed}])
