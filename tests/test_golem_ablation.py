"""Check aggregate rates, experiment boundaries and uncertainty transformations."""
from copy import deepcopy
from unittest import TestCase

from training.reuse.golem_ablation import paired


def fixture():
    meta = dict(method="golem-wide-v1", slurm="1", gpu="GPU", driver="D", release="r")
    arms = [dict(method=m, requests=48, tokens=96, correct=40, seconds=s, tokens_s=96/s,
                 calls_by_live={"1": 6, "2": 12}, gpu_s_correct=s/40)
            for m, s in (("baseline", 4.), ("wide", 3.))]
    result = dict(totals=arms, end_to_end=dict(n_pairs=6, speedup=4/3, speedup_ci95=(1., 2.)))
    return meta, result


class Aggregate(TestCase):
    def test_rates(self):
        meta, result = fixture()
        base, wide = paired(meta, "d", result)
        self.assertIsNone(base["low"])
        self.assertEqual(wide["calls"], 18)
        self.assertEqual((wide["correct_cost_saved_pct"], wide["low"], wide["high"]), (25., 0., 50.))
        for k, v in (("requests", 24), ("tokens", 97), ("seconds", 3.5), ("tokens_s", 21.),
                     ("gpu_s_correct", 1.), ("correct", 41)):
            bad = deepcopy(result)
            bad["totals"][1][k] = v
            with self.assertRaises(ValueError):
                paired(meta, "d", bad)

    def test_controlled_intervals(self):
        meta, result = fixture()
        meta["method"] = "compact-grouped-head-v1"
        for row in result["totals"]:
            row["concurrency"] = 4
        result["stats"] = dict(measured=[dict(r, calls=6) for r in result["totals"]])
        result["comparisons"] = [dict(concurrency=4, before="baseline", after="wide", identical=True,
                                      exact_references=True, units=6, correct_cost_saved_pct=25.,
                                      correct_cost_low=-5., correct_cost_high=34.)]
        self.assertEqual(paired(meta, "d", result)[1]["low"], -5.)
        result["comparisons"][0]["identical"] = False
        with self.assertRaises(ValueError):
            paired(meta, "d", result)
