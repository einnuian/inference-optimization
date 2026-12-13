import copy
import unittest

import numpy as np

from test_math_summary import rows
from training.reuse.complete_math import GROUPS, study_groups
from training.reuse.graphdraft import pattern_for
from training.reuse.math_panel import CAP
from training.reuse.math_summary import study_methods, summarize, validate
from training.reuse.narrow import ID_STUDY, ORDER_SHA, projection
from training.reuse.task_cost import comparisons, contrast, resamples, units


class TestPairedCost(unittest.TestCase):
    def setUp(self):
        self.identity = dict(n=8, slurm="job", gpu="A6000", cap=CAP)
        self.data = {"target/serial": rows(6, False), "vllm/target": rows(4, True),
                     "vllm/dspark": rows(2, True), "dspine/graph-15": rows(1, False)}

    def study(self):
        return {(r["method"], r["reference"], r["batch"]): r
                for r in comparisons(self.identity, self.data, trials=500)}

    def test_outcomes_and_cost_include_failed_attempts(self):
        values = self.study()
        x = values["dspine/graph-15", "vllm/dspark", 1]
        self.assertEqual((x["attempts"], x["identical"], x["correct"]), (16, 16, 6))
        self.assertEqual((x["seconds"], x["reference_seconds"]), (16, 32))
        self.assertAlmostEqual(x["seconds_per_correct"], 16/6)
        self.assertAlmostEqual(x["saved_per_correct_pct"], 50)
        self.assertEqual((x["accuracy_pp"], x["gained"], x["lost"]), (0, 0, 0))
        y = values["vllm/dspark", "vllm/target", 4]
        self.assertEqual(y["seconds"], 8)
        self.assertAlmostEqual(y["seconds_per_correct"], 8/6)
        self.assertNotIn(("dspine/graph-15", "vllm/target", 4), values)

    def test_repeats_are_matched_by_index(self):
        v = self.data["vllm/dspark"]
        for line in v:
            line["seconds"] = 1+min(x["index"] for x in line["responses"])+line["repeat"]
        out = units(validate(v, 8, True), 8, 4)
        np.testing.assert_array_equal(out[0], [3, 11])
        np.testing.assert_array_equal(out[1].sum(axis=1), [2, 4])
        self.assertEqual(out[2][4:8], out[2][:4])
        self.assertEqual(out[2][12:], out[2][8:12])
        with self.assertRaises(ValueError):
            contrast(out, (*out[:2], out[2][:-1]), resamples(8, 4, 100))

    def test_different_answers_report_accuracy_and_withhold_exact_speed(self):
        self.data["dspine/graph-15"][0]["responses"][0].update(output="a"*64, outcome="wrong")
        values = self.study()
        x = values["dspine/graph-15", "vllm/dspark", 1]
        self.assertEqual((x["identical"], x["gained"], x["lost"]), (15, 0, 1))
        self.assertEqual((x["accuracy_pp"], x["correct"], x["reference_correct"]), (-6.25, 5, 6))
        self.assertAlmostEqual(x["saved_per_correct_pct"], 40)
        rev = values["vllm/dspark", "dspine/graph-15", 1]
        self.assertEqual((rev["gained"], rev["lost"], rev["accuracy_pp"]), (1, 0, 6.25))
        summary = next(row for row in summarize(self.identity, self.data, trials=200)
                       if row["method"] == "dspine/graph-15")
        self.assertEqual(summary["serving_dspark_ratio"], "")

    def test_question_length_strata_and_batch_draws(self):
        for n in (4, 8, 16, 24, 32):
            for b in (1, 4):
                w = resamples(n, b, 300)
                np.testing.assert_array_equal(w, resamples(n, b, 300))
                self.assertEqual(w.shape, (0 if n == 4 else 300, n//b))
                for i in range(4//b):
                    self.assertTrue((w[:, i::4//b].sum(axis=1) == n//4).all())
        for n,b,k in [(5, 1, 100), (8, 2, 100), (8, 1, 99)]:
            with self.assertRaises(ValueError):
                resamples(n, b, k)

    def test_undefined_replicates_and_small_panel(self):
        q = np.ones(8)
        hit = np.ones((8, 2), dtype=int)
        yes = (q, hit, list(range(16)))
        all_good = (2*q, hit, yes[2])
        w = resamples(8, 1, 500)
        r = contrast(yes, all_good, w)
        self.assertEqual((r["defined_cost_resamples"], r["saved_low_pct"], r["saved_high_pct"]),
                         (500, 50, 50))
        rare = hit*0
        never = (q, rare, list(range(16, 32)))
        z = contrast(never, yes, w)
        self.assertEqual((z["saved_per_correct_pct"], z["seconds_per_correct"],
                          z["defined_cost_resamples"], z["accuracy_pp"]), ("", "", 0, -100))
        rare[0,0] = 1
        z = contrast(never, yes, w)
        self.assertLess(0, z["defined_cost_resamples"])
        self.assertLess(z["defined_cost_resamples"], 500)
        self.assertEqual((z["saved_low_pct"], z["saved_high_pct"]), ("", ""))
        self.assertNotEqual(z["accuracy_low_pp"], "")
        partial = units(validate(rows(1, True, n=4), 4, True), 4, 4)
        small = contrast(partial, partial, resamples(4,4))
        self.assertEqual((small["resamples"], small["saved_low_pct"], small["accuracy_low_pp"]), (0, "", ""))

    def test_projections_and_legacy_methods(self):
        self.assertEqual(study_methods({}, {}), [(k,p) for k,ps in GROUPS for p in ps])
        for cap in (8192, 32768):
            groups = [(k,p) for k,ps in study_groups(cap) for p in ps]
            checks = dict(warmups=2, projections=[])
            identity = dict(vocabulary=ORDER_SHA, suffix_ids=cap)
            for k,p in groups:
                if k == "target":
                    continue
                if "vocab-" in p:
                    control, rows_used, mode = projection(k,p)
                    self.assertIn((k,control), groups)
                    self.assertIn(mode, ID_STUDY)
                    self.assertEqual(rows_used, cap)
                    for i in range(2):
                        checks["projections"].append(dict(key=k, policy=p, warm=i, rows=cap,
                                                         capacity=cap+512))
                    p = control
                pattern_for(k,p,"cpu")
            self.assertEqual(len(checks["projections"]), 28)
            self.assertEqual(study_methods(identity, checks), groups)
            with self.assertRaises(ValueError):
                study_methods(dict(identity, vocabulary="other"), checks)
            for change in ("duplicate", "short", "oversize", "missing", "warm"):
                bad = copy.deepcopy(checks)
                first = bad["projections"][0]
                if change == "duplicate":
                    bad["projections"].append(first)
                elif change == "short":
                    first["rows"] = cap-1
                elif change == "oversize":
                    first["rows"] = cap+513
                elif change == "missing":
                    bad["projections"].pop()
                else:
                    first["warm"] = 2
                with self.assertRaises(ValueError):
                    study_methods(identity, bad)
