"""Ensure deterministic interventions preserve every earlier answer token."""
import unittest

import torch

from test_prompt_width import Cache
from training.reuse.forced_choice import SOURCES, continuation, summarize
from training.reuse.quality_cases import describe


class Intervention(unittest.TestCase):
    def sample(self, k, m, t, error=False):
        p, y = [4]*76, [2]*k
        y[13] = 369
        if k == 70:
            y[46] = 566
        c = Cache()
        def step(tokens):
            c.rows.extend(tokens)
            val = torch.zeros(7)
            n = len(c.rows)-len(p)
            val[6 if n > k else (1 if n == 21 and error else 2)] = 4.
            return val
        pref = describe(torch.tensor([0., 0., 4., 0., 0., 0., 0.]))
        row = continuation(step, c, p, y, m, pref, t, {6}, 128)
        self.assertEqual(c.rows, p+y+[t])
        self.assertEqual(row["completion"], y+[t, 6])
        return dict(row, status="correct")

    def test_matrix_and_recovery(self):
        rows = [self.sample(k, m, t) for k, pair in [(46, [27118, 566]), (70, [702, 1030])]
                for m in SOURCES for t in pair]
        summary = summarize(rows)
        self.assertEqual(summary["47"]["same"], [True, True])
        with self.assertRaises(ValueError):
            summarize(rows[:-1])
        with self.assertRaises(ValueError):
            summarize(rows[:-1]+rows[:1])
        with self.assertRaisesRegex(ValueError, "natural trajectory"):
            self.sample(46, "incremental", 566, True)
        with self.assertRaises(ValueError):
            self.sample(46, "split", 702)
        rows[0]["scores"] = {}
        with self.assertRaisesRegex(ValueError, "incoming"):
            summarize(rows)
