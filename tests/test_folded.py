"""Check the folded readout against the original normalization and transitions."""
import unittest
import torch
from torch import nn

from training.reuse.compact import Compact, Config
from training.reuse.continuation import Continuation
from training.reuse.folded import Folded
from training.reuse.history_benchmark import methods_for, explicit

try:
    from test_compact import TOY, Frozen
except ImportError:
    from .test_compact import TOY, Frozen


class FoldingTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng():
            torch.manual_seed(91)
            self.model = Compact(TOY).eval().double().requires_grad_(False)
            self.target = Frozen().eval().double()
            self.model.final.weight.copy_(torch.linspace(-.2, 1.8, TOY.target))
            self.slots = torch.randn(2, 7, TOY.width, dtype=torch.float64)

    def test_identity_with_scale_epsilon_and_predecessor(self):
        draft, head = self.model, self.target.head
        weights = head.weight.clone()
        readout = Folded(draft, head, chunk=5)
        for scale in (0., 1e-6, 1., 1000.):
            slots = scale*self.slots
            direct = head(draft.final(draft.project(slots)))
            torch.testing.assert_close(readout(slots), direct, rtol=1e-12, atol=1e-12)
            correction = draft.correction(self.target.emb(torch.arange(7)))
            torch.testing.assert_close(readout(slots)+correction, direct+correction,
                                       rtol=1e-12, atol=1e-12)
        self.assertTrue(torch.equal(head.weight, weights))
        self.assertEqual(readout.nbytes, 8*TOY.width*TOY.vocab)
        production = Config()
        self.assertEqual(production.target, 4*production.width)

    def test_dynamic_lengths_and_ranked_paths(self):
        torch.manual_seed(89)
        m, net = self.model, self.target
        policy = "graph-tree-best-d7-w31-flex-shared"
        left = methods_for(m, net, net, policies=("graph-7", policy), capture=False)
        right = methods_for(m, net, net, policies=("graph-7", policy), capture=False)
        readout = Folded(m, net.head, chunk=3)
        for key in left:
            direct, folded = left[key][1], right[key][1]
            folded.readout = readout
            for n in (1, 4, 7, 2):
                tokens = torch.randint(TOY.vocab, (1, n+1))
                out = net.model(tokens[:, :n])
                for d in (direct, folded):
                    d.begin(tokens, out, None, n)
                a, b = [d.propose(tokens, n)[0].ids for d in (direct, folded)]
                self.assertTrue(torch.equal(a, b))
                if key[1] == policy:
                    self.assertEqual(explicit(a, direct.refiner.tree), explicit(b, folded.refiner.tree))

    def test_bfloat16_has_rounding_and_keeps_storage_precision(self):
        model = self.model.bfloat16()
        head = self.target.head.bfloat16()
        projected = Folded(model, head, chunk=8)
        slots = self.slots.bfloat16()
        before = head(model.final(model.project(slots)))
        result = projected(slots)
        self.assertEqual(projected.weight.dtype, torch.bfloat16)
        self.assertEqual(result.dtype, before.dtype)
        torch.testing.assert_close(result, before, rtol=.04, atol=.03)

    def test_unsupported_heads_and_models_fail_early(self):
        head = self.target.head
        for bad in (nn.Linear(TOY.target, TOY.vocab), nn.Linear(TOY.target, 9, bias=False)):
            with self.assertRaises(ValueError):
                Folded(self.model, bad.double().requires_grad_(False).eval())
        for cls in ("adapter", "same-row"):
            with self.assertRaises(ValueError):
                Folded(Continuation(cls, TOY).double().eval().requires_grad_(False), head)
        for chunk in (0, -1, 1.2):
            with self.assertRaises(ValueError):
                Folded(self.model, head, chunk=chunk)
        with self.assertRaises(ValueError):
            Folded(self.model.train(), head)
        with self.assertRaises(ValueError):
            Folded(self.model.eval().requires_grad_(True), head)
        head.weight[1, 0] = torch.inf
        with self.assertRaises(ValueError):
            Folded(self.model.requires_grad_(False), head)
