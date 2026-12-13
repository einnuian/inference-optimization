"""Verify every packed arm, full DSpine alternative and independent Qwen control."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import torch

from test_native_score import fixture
from training.reuse.artifacts import digest
from training.reuse.forecast_benchmark import (FIXED, LONG, POLICIES, check_trajectory, evidence,
                                               validate_checks, validate_records)
from training.reuse.native_panel import FORECAST_PROFILES, controlled_methods, schedule
from training.reuse.native_score import collect, draws, pairs, summary


class TestForecastBenchmark(TestCase):
    def test_complete_comparisons_and_order(self):
        for profile in FORECAST_PROFILES:
            with TemporaryDirectory() as directory:
                path = Path(directory)
                data = fixture(path, profile)
                results, _ = collect(path, data)
                names = {"/".join(x) for x in controlled_methods(profile)}
                self.assertEqual(len(POLICIES), 10)
                self.assertEqual(len(names), 17)
                self.assertIn(("controlled", None), schedule(profile))
                _, metrics = summary(results, data, lambda i, ids: "correct")
                comparisons = pairs(metrics, draws(4), True)
                for policy in POLICIES:
                    controls = {x["reference"] for x in comparisons if x["method"] == "dspine/"+policy}
                    self.assertTrue({"target/serial", "transformers/generate", "dspine/graph-15",
                                     "dspine/"+LONG} <= controls)
                    self.assertEqual("sglang/dspine" in controls, profile == "dspine-forecast")
                    self.assertEqual("sglang/target" in controls, profile == "dspine-forecast")
                self.assertEqual(schedule("dspine-forecast"), [("sglang/target", 0), ("sglang/dspine", 0),
                                 ("controlled", None), ("sglang/dspine", 1), ("sglang/target", 1)])
                key = "dspine/"+next(iter(POLICIES))
                row = results[key][1, 0]
                for k, v in (("verification", [[31, 0, 0, 0]]), ("packed_calls", 0),
                             ("matrix", "b"*64), ("trace", "a"*64), ("ids", [3, 9])):
                    before = row[k]
                    row[k] = v
                    with self.assertRaises(ValueError, msg=k):
                        validate_records(results, 4)
                    row[k] = before

    def test_counts_after_full_first_or_early_end(self):
        self.assertEqual(evidence(FIXED[0], None, []), {})
        for policy, (mode, size) in POLICIES.items():
            row = dict(rounds=0, accepted=0, ids=[2], trace=digest([]), **evidence(policy, None, []))
            self.assertEqual((row["matrix"], row["projected_scores"]), (None, 0))
            check_trajectory(row, policy)
            steps = [[31, 23, 24, 0], [31, 0, 1, 0], [31, 2, 2, 0]]
            full = int(mode != "fixed")
            draft = SimpleNamespace(rule=mode, size=size, full_calls=full, rounds=3,
                                    pack=SimpleNamespace(ids=torch.arange(size), ready=True))
            row = dict(rounds=3, accepted=25, ids=[2]*28, trace=digest(steps),
                       **evidence(policy, draft, steps))
            self.assertEqual(row["projected_scores"], 23*(full*151936+(3-full)*size))
            self.assertEqual(row["refreshed_rows"], 1024 if mode in ("forecast", "combined", "prompt") else 0)
            check_trajectory(row, policy)
            with self.assertRaises(ValueError):
                check_trajectory(dict(row, projected_scores=True), policy)
            for event in ([31, 23, 23, 0], [31, 24, 24, 0], [31, 23, 24, 1], [31, 23., 24, 0]):
                altered = [event]+steps[1:]
                with self.assertRaises(ValueError):
                    check_trajectory(dict(row, verification=altered, trace=digest(altered)), policy)
            draft.pack.ready = False
            with self.assertRaises(ValueError):
                evidence(policy, draft, steps)
        with self.assertRaises(ValueError):
            validate_checks({"forecast": {"training": ""}})
