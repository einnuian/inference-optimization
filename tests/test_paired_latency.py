"""Verify ready times, order reversal, uncensored cost and the batch API boundary."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from test_paired_decode import Engine, Script
from test_paired_score import example, grader, sample
from training.reuse.artifacts import digest
from training.reuse.paired_benchmark import measure
from training.reuse.paired_decode import POLICIES
from training.reuse.paired_latency import endpoints, observe_first, trace
from training.reuse.paired_score import collect, evidence, summarize_runs


def observe(row):
    key = row["repeat"], row["group"], row["order"], row["method"]

    def step(mark):
        if mark:
            if key[-1].startswith("successive/"):
                mark(0, .25)
                mark(1, .75)
            else:
                mark(1, .125)
                mark(0, .875)
        return row["seconds"]*(1.1 if mark else 1), deepcopy(row["ids"]), deepcopy(row["details"])
    _, row["observed"] = trace(key, step)


class TimeToAnswer(unittest.TestCase):
    def test_observation_order_and_unmodified_primary(self):
        orders = []
        for rep in (0, 1):
            steps = []
            key = rep, 0, 0, "joint/serial"

            def one(mark):
                steps.append(bool(mark))
                if mark:
                    mark(0, .1)
                    mark(1, .3)
                return (2. if mark else 1.), [[7], [8]], {}

            primary, timing = trace(key, one)
            self.assertEqual(steps, [observe_first(key), not observe_first(key)])
            self.assertEqual(primary[0], 1.)
            self.assertEqual(timing["seconds"], 2.)
            self.assertEqual(timing["ready"], [.1, .3])
            orders.append(steps)
        self.assertEqual(orders[0], orders[1][::-1])

        def twice(mark):
            if mark:
                mark(0, .1)
                mark(0, .3)
            return 1., [[8], [9]], {}
        with self.assertRaises(ValueError):
            trace(key, twice)

    def test_time_to_both_includes_every_attempt(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = sample(folder, True)
            records, _ = collect(folder, data)
            plain, rates, old = summarize_runs(records, data, grader)
            self.assertTrue(all("latency_a" not in row for row in old))
            for name, table in records.items():
                if name.startswith(("transformers/", "sglang/")):
                    continue
                for row in table.values():
                    observe(row)
            data["latency"] = True
            totals, replay, ledger = summarize_runs(records, data, grader)
            self.assertEqual(replay, rates)
            for a, b in zip(plain, totals):
                self.assertEqual(a, {k: b[k] for k in a})
                if b["method"].startswith(("transformers/", "sglang/")):
                    self.assertEqual(b["endpoint"], "batch_return")
                    self.assertEqual(b["tracked_time_ratio"], "")
                    self.assertEqual(b["mean_first_ready_s"], b["mean_both_ready_s"])
                else:
                    self.assertEqual(b["tracked_same_groups"], 8)
                    self.assertAlmostEqual(b["tracked_time_ratio"], 1.1)
                    self.assertAlmostEqual(b["mean_latency_s"], .5)
                    self.assertLess(b["mean_first_ready_s"], b["mean_both_ready_s"])
            self.assertTrue(all(x["latency_a"] > 0 and x["latency_b"] > 0 for x in ledger))
            self.assertTrue(all(x["delivered_grade_b"] == x["grade_b"] for x in ledger))
            self.assertTrue(all(x["delivered_tokens_a"] == x["tokens_a"] for x in ledger))
            original = records["joint/chain"][1, 2]["observed"]
            original["ids"][0] = [1, 9]
            original["details"]["stats"]["outputs"][0] = digest([1, 9])
            adjusted, _, new = summarize_runs(records, data, lambda j, seq: "wrong" if seq == [1, 9] else "correct")
            self.assertEqual(sum(x["delivered_grade_a"] == "wrong" for x in new), 1)
            self.assertTrue(all(x["grade_a"] == "correct" for x in new))
            record = next(x for x in adjusted if x["method"] == "joint/chain")
            self.assertEqual(record["tracked_same_groups"], 7)
            self.assertEqual(record["tracked_time_ratio"], "")

    def test_missing_time_or_impossible_completion_order(self):
        method = "joint/chain"
        row = dict(method=method, repeat=1, group=1, order=0, ids=[[2, 9], [9]],
                   details=example(method), seconds=1.)
        observe(row)
        data = dict(cap=3, eos=[9], latency=True)
        self.assertEqual(endpoints(row, data, evidence)["latency_b"], .125)
        for values in ([0., .4], [.8, None], [.8, .9], [2., .9], [.4], [float("nan"), .1]):
            changed = deepcopy(row)
            changed["observed"]["ready"] = values
            with self.assertRaises(ValueError):
                endpoints(changed, data, evidence)
        row["observed"]["ids"] = [[3, 9], [9]]
        with self.assertRaises(ValueError):
            endpoints(row, data, evidence)
        row["observed"]["details"]["stats"]["outputs"][0] = digest([3, 9])
        self.assertFalse(endpoints(row, data, evidence)["observed_exact"])

    @patch("torch.cuda.synchronize")
    def test_host_callbacks_do_not_change_tokens(self, _):
        prompts = [torch.tensor([[2, 30]]), torch.tensor([[6, 8, 1]])]

        def run(mark):
            d = {POLICIES["chain"]: [Script(15), Script(15)]}
            return measure(Engine(), d, "joint/chain", prompts, 35, {32}, mark=mark)

        baseline, clocks = trace((0, 0, 0, "joint/chain"), run)
        self.assertEqual(baseline[1:], (clocks["ids"], clocks["details"]))
        self.assertLess(clocks["ready"][0], clocks["ready"][1])
        self.assertLessEqual(clocks["ready"][1], clocks["seconds"])
