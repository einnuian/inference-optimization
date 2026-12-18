"""Keep proposal calibration and validation on different conversations."""
from dataclasses import replace
from unittest import TestCase

import torch

from test_route_study import specimen
from training.reuse import successor_compare as study
from training.reuse.route_study import limits


def item(i):
    row = specimen(i, 32, 7)
    # Every third start has an out-of-shortlist first prediction.
    row.table["target"][::3, 0] = -1
    return replace(row, limits=limits(row.table, 128))


class Study(TestCase):
    def test_direction(self):
        rows = [item(i) for i in range(16)]
        a, b = study.split(rows, 12, 4)
        model, scale, training = study.train(a)
        self.assertEqual(training[1.], sum(r.limits["original"] for r in a))
        self.assertEqual(training[scale], min(training.values()))
        results = [study.score(model, scale, x) for x in b]
        self.assertEqual(len(study.compare(results)), 7)
        for x in results:
            self.assertLess(x["present"], x["labels"])
            self.assertGreaterEqual(x["aligned_nll"], 0.)
            self.assertTrue(0 <= x["aligned_correct"] <= x["present"])
        zero = study.score(model, scale, specimen(16, n=0))
        self.assertEqual(set(results[0]), set(zero))
        self.assertEqual(zero["aligned"], 0)
        for data in (rows[::-1], rows[1:], rows[:12]+rows[8:12]):
            with self.assertRaises(ValueError):
                study.split(data, 12, 4)

    def test_bounds(self):
        x = item(3)
        logits = x.table["scores"].log_softmax(-1)
        order = study.counts({"a": logits, "b": logits}, x.table["target"])
        self.assertEqual(order["a"], order["b"])
        self.assertEqual(order["a"], x.limits["original"])
        with self.assertRaises(ValueError):
            study.counts({}, x.table["target"])
        with self.assertRaises(ValueError):
            study.counts({"a": logits[:, :2]}, x.table["target"])

    def test_effect(self):
        cases = []
        for i in range(16):
            row = {k: 10 for k in ("original", "half", "fixed", "confidence", "train_scale", "current", "rotated")}
            cases.append(dict(row, source=i%4, aligned=8))
        for x in study.compare(cases):
            self.assertEqual((x["break_even_ratio"], x["wins"]), (1.25, 16))
            self.assertAlmostEqual(x["saved_pct"], 20.)
            self.assertAlmostEqual(x["low"], 20.)
