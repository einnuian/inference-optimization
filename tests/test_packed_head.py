"""Physical score rows must match the independent masked replay."""
import unittest
import torch

from training.reuse.forecast_vocab import RULES, choose
from training.reuse.packed_head import PackedHead
from training.reuse.vocabulary import top16


class PackedHeadTests(unittest.TestCase):
    def test_matches_each_replay_rule_and_preserves_pointers(self):
        g = torch.Generator().manual_seed(44)
        # Integer-valued inputs give exact matrix products and many cutoff ties.
        weight = torch.randint(-2, 3, (127, 32), generator=g).float()
        hidden = torch.randint(-2, 3, (23, 32), generator=g).float()
        prior = torch.randperm(127, generator=g)[:86]
        original = prior.clone()
        matrices = {(rule, k): PackedHead(weight, prior, k, rule, reserve=12, context=5)
                    for rule in RULES for k in (21, 48)}
        ptr = lambda p: (p.ids.data_ptr(), p.packed.data_ptr())
        addresses = {k: ptr(p) for k, p in matrices.items()}
        for j in range(3):
            first = torch.randint(-2, 3, (23, 127), generator=g).float()
            prefix = torch.randint(127, (j*8+2,), generator=g)
            choices = choose(prior, prefix, first, sizes=(21, 48), reserve=12, context=5)
            for key, head in matrices.items():
                head.reset()
                self.assertEqual(head.ready, key[0] == "fixed")
                if not head.ready:
                    head.freeze(first, prefix)
                ids = choices[key]
                self.assertTrue(head.ready)
                self.assertEqual(addresses[key], ptr(head))
                self.assertTrue(torch.equal(head.ids.sort().values, ids))
                self.assertTrue(torch.equal(head.ids[:head.cut], original[:head.cut]))
                self.assertTrue(torch.equal(head.packed, weight[head.ids]))
                self.assertTrue(torch.equal(head.project(hidden), (hidden @ weight.T)[:, head.ids]))
                expected = ids[top16((hidden @ weight.T)[:, ids])]
                self.assertTrue(torch.equal(head.shortlist(hidden), expected))
                with self.assertRaises(ValueError):
                    head.freeze(first, prefix)
        self.assertTrue(torch.equal(original, prior))

    def test_all_equal_and_tokens_outside_training(self):
        weight = torch.ones(128, 4)
        head = PackedHead(weight, torch.arange(117, 20, -1), 32, "combined", reserve=8, context=3)
        head.freeze(torch.ones(2, 128), torch.tensor([15, 3, 3, 2]))
        self.assertEqual(head.shortlist(torch.zeros(7, 4))[0].tolist(),
                         list(range(8))+list(range(94, 102)))
        self.assertTrue(torch.equal(head.ids[:24], torch.arange(117, 93, -1)))

    def test_reject_bad_modes_and_incomplete_state(self):
        w = torch.ones(128, 4)
        ids = torch.arange(80)
        for name in ("unknown", "prompt"):
            with self.assertRaises(ValueError):
                PackedHead(w.clone().requires_grad_(name == "prompt"), ids, 32, name, reserve=8, context=4)
        head = PackedHead(w, ids, 32, "first", reserve=8, context=4)
        with self.assertRaises(ValueError):
            head.freeze(torch.zeros(23, 127), torch.tensor([1, 2]))
        with self.assertRaises(ValueError):
            head.freeze(torch.zeros(23, 128), torch.tensor([1]))
