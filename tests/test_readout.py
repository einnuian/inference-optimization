from collections import Counter
import unittest

import torch

from training.reuse.readout import basis, categories, lookup, project, summarize


class TestReadout(unittest.TestCase):
    def test_subspace_projection_and_independent_control(self):
        torch.manual_seed(13)
        w, s = torch.randn(64, 11), torch.randn(64)
        q = basis(w, s)
        h = torch.randn(21, 11) @ w.T * s
        expected, retained = project(h, q)
        torch.testing.assert_close(expected, h)
        torch.testing.assert_close(retained, torch.ones_like(retained))
        test = torch.randn(7, 64)
        y, _ = project(test, q)
        torch.testing.assert_close((test-y) @ q, torch.zeros(7, 11), atol=2e-6, rtol=0)
        with self.assertRaises(ValueError):
            basis(w, torch.zeros_like(s))
        with self.assertRaises(ValueError):
            project(torch.zeros(1, 64), q)

    def test_lookup_and_observable_recency(self):
        self.assertEqual(lookup([2, 3, 4, 6, 2, 3, 9, 2, 3]), (2, 9))
        self.assertEqual(lookup([2, 3, 4, 5, 3, 7, 2, 3]), (2, 4))
        self.assertEqual(lookup([0, 1, 2]), (0, None))
        self.assertEqual(lookup([2, 2, 2, 2]), (3, 2))
        count = Counter({1: 33})
        self.assertEqual(categories([1, 2, 3], 1, .9, count, 1), ("all", "earlier", "confident", "frequent"))
        self.assertEqual(categories([1, 2, 3], 2, .8, count, 1), ("all", "recent", "uncertain", "rare"))
        self.assertIn("absent", categories([1], 0, .99, count, 3))
        self.assertEqual(summarize({"small": [dict(first=1)]}), [])
