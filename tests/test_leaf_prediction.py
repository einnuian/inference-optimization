"""Check outcome isolation, controls and end-to-end policy replay."""
from dataclasses import replace
import unittest

import torch

from training.reuse.leaf_actions import effects, offers
from training.reuse.leaf_prediction import (Example, POLICIES, crossfit, evaluate, fit,
                                             permute, regress, select)
from training.reuse.leaf_value import paths


def item(i):
    generator = torch.Generator().manual_seed(i)
    a = offers(torch.randn(20, 7, 16, 16, generator=generator))
    labels = torch.full((len(a.x), 7), -1)
    for j in range(0, len(a.x), 2):
        full = [()]+paths(a.tree.lane[j].tolist(), a.tree.parent[j].tolist())
        add = 8+j%15
        seq = full[int(a.parent[j, add])]+(int(a.lane[j, add]),)
        labels[j, :len(seq)] = torch.tensor(seq)
    return Example(str(i), a, effects(a, labels))


class ValuePrediction(unittest.TestCase):
    def test_permutation_keeps_depth_margins(self):
        y = torch.arange(50, dtype=torch.float64)
        d = torch.arange(50)%3+1
        moved = permute(y, d)
        self.assertFalse(torch.equal(moved, y))
        for k in range(1, 4):
            self.assertEqual(moved[d == k].sort().values.tolist(), y[d == k].tolist())
        self.assertTrue(torch.equal(moved, permute(y, d)))

    def test_regression_keeps_constant_and_differentiates_signal(self):
        x = torch.arange(11, dtype=torch.float64)[:, None].expand(11, 3)
        w = torch.ones(len(x))
        linear = regress(x, torch.full((11,), 2.), w, logistic=False)
        torch.testing.assert_close(linear.output(x), torch.full_like(w.double(), 2.))
        binary = regress(x, x[:, 0] > 5, w, logistic=True)
        self.assertGreater(float(binary.output(x)[-1]), 1.)
        self.assertLess(float(binary.output(x)[0]), -1.)
        with self.assertRaises(ValueError):
            regress(x, w, 0*w, logistic=True)

    def test_evaluation_cannot_fit_on_its_own_labels(self):
        group = [item(i) for i in range(12)]
        model = fit(group[:-1])
        case = group[-1]
        with self.assertRaises(ValueError):
            list(evaluate(group[0], model))
        with self.assertRaises(ValueError):
            fit(group+[case])
        records = list(evaluate(case, model))
        self.assertEqual(tuple(r["policy"] for r in records), POLICIES)
        self.assertEqual(records[0]["calls"], records[0]["baseline"])
        self.assertTrue(all(r["oracle"] <= r["calls"] and r["mse"] >= 0 for r in records))
        alt = replace(case, labels=effects(case.candidates, torch.full((20, 7), -1)))
        for key, values in model.predict(case.candidates, case.cap).items():
            expected = select(case.candidates, values)[0]
            other = model.predict(alt.candidates, alt.cap)[key]
            self.assertTrue(torch.equal(expected, select(alt.candidates, other)[0]))
        fixed = torch.zeros_like(case.candidates.depth).double()
        self.assertTrue((select(case.candidates, fixed)[0] == -1).all())

    def test_crossfit_holds_out_all_three_prompts(self):
        rows = {i: item(i) for i in range(1, 31)}
        out = list(crossfit(rows))
        self.assertEqual(len(out), 30*len(POLICIES))
        for r in out:
            self.assertEqual(r["training"], 27)
            self.assertEqual(r["source"], (int(r["prompt"])-1)%10)
        del rows[30]
        with self.assertRaises(ValueError):
            list(crossfit(rows))

    def test_edited_route_attributes_the_observed_saving(self):
        group = [item(i) for i in range(30)]
        model = fit(group[:15])
        rows = [r for e in group[15:] for r in evaluate(e, model, attribution=True)]
        self.assertTrue(any(r["calls"] != r["baseline"] for r in rows))
        for r in rows:
            self.assertEqual(r["saved_calls"]-r["extra_calls"], r["baseline"]-r["calls"])
            self.assertLessEqual(r["beneficial"]+r["harmful"], r["altered"])
        e = group[-1]
        bad = replace(e.labels, value=e.labels.value+e.labels.hit*5.)
        with self.assertRaisesRegex(ValueError, "Edited-route"):
            list(evaluate(replace(e, labels=bad), model))
