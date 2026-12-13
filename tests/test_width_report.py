"""Pair every seed within a conversation and check width effects numerically."""
from unittest import TestCase

from training.reuse.width_report import MODELS, SEEDS, check_alternatives, tables


def sample():
    return [dict(window=i, model=model, seed=seed, length=7, base=1, chain=i,
                 tree15=i+int(model == "compact-read"), tree31=i+1)
            for i in range(1, 6) for model in MODELS for seed in SEEDS]


class WidthReportTests(TestCase):
    def test_cross_width_and_interaction(self):
        rows = sample()
        output = tables(rows, groups=5, trials=200)
        report = {(r["model"], r["reference"], r["metric"], r["compare"]): r for r in output["effects"]}
        self.assertEqual(len(report), 40)
        for a, b, expected in (("tree15", "tree15", 1), ("tree15", "tree31", 0),
                               ("tree31-chain", "tree31-chain", 0)):
            effect = report["compact-read", "compact", a, b]
            self.assertEqual([effect[k] for k in ("difference", "low", "high")], [expected]*3)
            self.assertEqual(effect["improved"], expected*5)
        for r in output["matches"]:
            self.assertEqual(r["matched"], sum(r[f"at_least_{j}"] for j in range(1, 8)))
            self.assertEqual(r["matched"]-15, r["gain"]-r["loss"])

    def test_identity_and_horizon(self):
        rows = sample()
        for changed in (rows[:-1], rows+[rows[1]], rows[1:]+[rows[-1]],
                        [dict(rows[0], length=1)]+rows[1:], [dict(rows[0], tree15=4)]+rows[1:]):
            with self.assertRaises(ValueError):
                tables(changed, groups=5)

    def test_eligible_root_and_nested_widths(self):
        r = dict(first_rank=3, roots15=2, roots31=4, length=7, tree15=0, tree31=2)
        for k in (1, 2, 4, 8):
            for width in (15, 31):
                r[f"tree{width}_first{k}"] = int(k >= 3)
        check_alternatives(r)
        for change in (dict(first_rank=0), dict(roots15=3), dict(tree31_first4=0),
                       dict(tree15_first2=1), dict(roots31=17)):
            with self.assertRaises(ValueError):
                check_alternatives(dict(r, **change))
