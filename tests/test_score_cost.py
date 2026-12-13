"""Measure score readout setup and bound traffic without inventing the last advance."""
from copy import deepcopy
from itertools import product
from unittest import TestCase

from training.reuse import score_benchmark as bench
from training.reuse.native_panel import controlled_methods
from training.reuse.score_cost import boundary, costs, storage


def fixture():
    c = bench.Config()
    data = dict(profile="scores", workload="gsm8k", count=2, inputs=[[4]*34, [3, 4, 7]])
    checks = dict(projection_bytes=2*c.vocab*c.width, history_bytes=(2*c.vocab+20)*c.window,
                  score_seconds=1., base_seconds=.5,
                  paired=[dict(method=k, same=7, common=29) for k in (bench.FOLDED, bench.REUSE)]*2)
    entries, records = [], {}
    for key, policy in controlled_methods("scores"):
        k = key+"/"+policy
        entries.append(dict(method=k, attempts=4, tokens=22, correct=3,
                            seconds=3. if key == bench.REUSE else 4.))
        records[k] = {(rep, i): dict(ids=[1]*n, rounds=i*2+1)
                      for rep in (0, 1) for i, n in enumerate([2, 9])}
    return data, checks, 10**9, entries, records


class TestProjectionCost(TestCase):
    def test_ties_and_no_gain(self):
        self.assertEqual(boundary(.5, 16, 4., 3.), 9)
        self.assertEqual(boundary(.04, 16, 4., 3.), 1)
        for sec in (4., 5.):
            self.assertEqual(boundary(.5, 16, 4., sec), "")
        for missing in (0., float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                boundary(missing, 8, 4., 3.)

    def test_all_possible_last_advances(self):
        width = 151936*2
        self.assertFalse(any(storage(3, 1, 0).values()))
        for rounds in (1, 2, 3, 4):
            options = {}
            for steps in product(range(1, 9), repeat=rounds):
                options.setdefault(1+sum(steps), []).append(sum(steps[:-1]))
            for n, saved in options.items():
                s = storage(34, n, rounds)
                self.assertEqual(s["update_bytes_low"], min(saved)*width)
                self.assertEqual(s["update_bytes_high"], max(saved)*width)
                self.assertEqual(s["score_operand_bytes"], rounds*width*32)
                self.assertEqual(s["reset_bytes"], 32*width)
                self.assertEqual(s["prompt_rows"], 32)
        for bad in ((1, 1, 1), (0, 2, 1), (32, 10, 1), (1, 2, 0), (33, 1, True)):
            with self.assertRaises(ValueError):
                storage(*bad)

    def test_charge_once_and_keep_baselines(self):
        result = costs(*fixture())
        self.assertEqual(len(result), 27)
        for r in result:
            family, policy = r["method"].split("/")
            self.assertEqual(r["all_policies_peak_bytes"], 10**9)
            self.assertEqual(r["charged_gpu_s_per_correct"], r["charged_seconds"]/3)
            self.assertEqual(r["charged_gpu_s_per_1000"], r["charged_seconds"]*1000/22)
            if family == bench.REUSE:
                self.assertEqual(r["direct_control"], "compact-scores/"+policy)
                self.assertEqual(r["charged_seconds"], 4.)
                self.assertEqual(r["first_faster_request_count"], 5)
                self.assertEqual(r["prompt_rows"], 70)
                self.assertEqual(r["prompt_copy_bytes"], 70*2*151936)
                self.assertEqual(r["score_history_bytes"], 9724544)
            else:
                self.assertEqual(r["charged_seconds"], 4.5 if family == bench.FOLDED else 4.)
                self.assertEqual(r["score_history_bytes"], 0)
                self.assertEqual(r["first_faster_request_count"], "")
                self.assertEqual(r["prompt_rows"], 0)

    def test_missing_denominator_or_check(self):
        args = fixture()
        args[3][0]["correct"] = 0
        self.assertEqual(costs(*args)[0]["charged_gpu_s_per_correct"], "")
        for change in ("history", "panel", "length", "responses", "attempts", "peak", "profile"):
            d, c, peak, totals, records = deepcopy(args)
            if change == "history":
                c["history_bytes"] += 1
            elif change == "panel":
                totals.pop()
            elif change == "length":
                records[bench.REUSE+"/"+bench.CHAIN][1, 0]["rounds"] = 0
            elif change == "responses":
                records["target/serial"].pop((1, 1))
            elif change == "attempts":
                totals[0]["attempts"] = 3
            elif change == "peak":
                peak = 12
            else:
                d["profile"] = "fold"
            with self.subTest(change=change), self.assertRaises(ValueError):
                costs(d, c, peak, totals, records)
