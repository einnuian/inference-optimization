"""Verify the matched restart schedule on short and complete training windows."""
import unittest

import torch

from test_compact import TOY, Frozen
from training.reuse.compact import Compact
from training.reuse.horizon_steps import BATCH, COUNT, minibatch, order, pair, schedule, update
from training.reuse.horizons import resize


class Steps(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(77)
        self.net = Compact(TOY)
        self.rows = [dict(prompt_ids=[4, 7], completion_ids=list(range(1+(i%16))))
                     for i in range(5000)]
        self.index = order(self.rows)

    def test_first_and_last_batch(self):
        self.assertEqual((BATCH, COUNT), (8, 256))
        self.assertEqual(len(set(self.index)), 2048)
        self.assertEqual(order(self.rows), self.index)
        starts = []
        for i in (1, COUNT):
            examples, r = minibatch(self.rows, self.index, i, 64, [7, 15])
            lengths = [len(y["completion_ids"]) for y, _ in examples]
            starts.append(r["starts"])
            self.assertEqual(r["anchors"], sum(lengths))
            self.assertEqual(r["tokens"], 16+sum(lengths))
            self.assertLessEqual(r["valid7"], r["valid15"])
            for n in (7, 15):
                self.assertEqual(r[f"valid{n}"], sum(sum(max(0, k-j) for j in range(n)) for k in lengths))
        self.assertNotEqual(*starts)
        self.assertAlmostEqual(schedule(1), 2.5e-6)
        self.assertEqual(schedule(16), schedule(COUNT))
        for i in (0, COUNT+1):
            with self.assertRaises(ValueError):
                schedule(i)
        with self.assertRaises(ValueError):
            order(self.rows[:2047])

    def test_teacher_and_parent_remain_frozen(self):
        target = Frozen()
        for n in (7, 15):
            base = resize(self.net, n)
            models, opts = pair(base, "cpu")
            saved = base.positions.clone()
            cases, x = minibatch(self.rows, self.index, 1, 512, (n, n+8))
            with self.assertRaises(ValueError):
                update(models, opts, target, cases[:-1], x, 1)
            report = update(models, opts, target, cases, x, 1, 4)
            self.assertEqual(report["exposure"], x)
            self.assertEqual(report["metrics"][str(n)]["new_weight"], 0.)
            self.assertTrue(torch.equal(base.positions, saved))
            for m in models:
                self.assertFalse(torch.equal(m.positions[:n], saved))
                norms = report["metrics"][str(m.c.slots)]["position_norms"]
                self.assertEqual(len(norms), m.c.slots)
                self.assertGreater(norms[0], 0.)
                self.assertAlmostEqual(sum(report["metrics"][str(m.c.slots)]["fractions"]), 1., places=6)
            self.assertTrue(all(p.grad is None for p in target.parameters()))
        with self.assertRaises(ValueError):
            pair(self.net.bfloat16(), "cpu")
