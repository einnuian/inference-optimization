"""Check token aggregation, history limits and the frozen score reference."""
from unittest import TestCase

import torch

from test_compact import Frozen, TOY
from training.reuse.compact import CompactDraft
from training.reuse.continuation import Continuation
from training.reuse.literal_attention import MODES, distribution, measure, proposals
from training.reuse.retrieval_probe import score


class LiteralTest(TestCase):
    def test_aggregate_and_skip_empty_support(self):
        ids = torch.tensor([2, 3, 2, 1])
        p = torch.tensor([[[.25, .25, .5, 0.], [0., 0., 0., 0.]]])
        w = distribution(ids, p, 4)
        torch.testing.assert_close(w, torch.tensor([[[0., 0., .75, .25], [0., 0., 0., 0.]]]))
        for bad in (ids[:2], ids+1, ids-3, ids.float()):
            with self.assertRaises(ValueError):
                distribution(bad, p, 4)
        with self.assertRaises(ValueError):
            distribution(ids, -p, 4)

    def test_preceding_or_confirmed_successor(self):
        m = Continuation("same-row", TOY).eval()
        m.gate.weight.data.normal_()
        wrap = CompactDraft(m, Frozen(), "fresh")
        memory = m.memory([torch.randn(4, TOY.target) for _ in TOY.taps])
        ids = torch.tensor([14, 0, 5, 6, 7, 8])
        arms = list(proposals(m, wrap, memory, ids))
        self.assertEqual([x[0] for x in arms], ["original", *MODES])
        expected = score(wrap, ids[-1:], m(memory, torch.tensor([4]), wrap.embed(ids[-1:])), [2, 1])
        observed = measure(wrap, arms[0][1], ids[-1:], [2, 1], None)
        self.assertEqual(expected, {k: observed[k] for k in expected})
        for key, logits, mass in arms[1:]:
            suffix = [5, 6, 7] if key.endswith("current") else [6, 7, 8]
            for j in range(TOY.slots):
                self.assertEqual(torch.where(mass[0, j] > 0)[0].tolist(), suffix[j:])
            self.assertTrue(torch.equal(logits[:, 3:], arms[0][1][:, 3:]))
        changed = ids.clone()
        changed[0] = 3
        for (_, a, _), (_, b, _) in zip(arms, proposals(m, wrap, memory, changed), strict=True):
            self.assertTrue(torch.equal(a, b))
        with self.assertRaises(ValueError):
            list(proposals(m, wrap, memory, ids[:4]))
