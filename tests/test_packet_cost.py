"""Check synchronous group clocks and paired uncertainty over complete requests."""
from unittest import TestCase

from training.reuse import packet_cost as g

METHODS = ["control", "draft", "sglang/target", "sglang/dspine"]


def generated(count=24):
    data = dict(count=count, labels=list(map(str, range(count))))
    rows = []
    for rep in range(2):
        for method in METHODS:
            for w in (1, 4):
                for i in range(0, count, w):
                    group = list(range(i, i+w))
                    latency = 2. if method in ("control", "sglang/target") else 1.
                    rows.append(dict(method=method, indices=group, seconds=latency, repeat=rep,
                                     ids=[[1,99] for _ in group], first=[.1]*w, ready=[.9]*w))
    return data, rows


def graded(data, rows, verdict="correct"):
    return g.grouped(data, rows, METHODS, lambda i, x: verdict if x[0] == 1 else "wrong")


class TestCosts(TestCase):
    def test_clock(self):
        data, rows = generated()
        cells = graded(data, rows)
        table = g.summarize(data, cells, METHODS, "control")
        for r in table:
            self.assertEqual(r["requests"], 48)
            w = r["concurrency"]
            t = r["return_p50"]
            self.assertEqual(r["seconds"], 48*t/w)
            self.assertEqual(r["gpu_s_correct"], t/w)
        pairs = g.contrasts(cells, 24, "control", [("control", "draft")])
        for r in pairs:
            self.assertTrue(r["exact_win"])
            self.assertEqual((r["low"], r["high"], r["correct_cost_low"]), (50., 50., 50.))

    def test_quality(self):
        data, rows = generated()
        for r in rows:
            if r["method"] == "sglang/dspine" and r["indices"] == [0]:
                r["ids"][0] = [2,99]
        cells = graded(data, rows)
        table = g.summarize(data, cells, METHODS, "control")
        self.assertEqual((table[3]["lost"], table[3]["equal_target"]), (2, 46))
        pair = g.contrasts(cells, 24, "control", [("sglang/target", "sglang/dspine")])
        self.assertFalse(pair[0]["exact_win"])
        self.assertLess(pair[0]["correct_cost_saved_pct"], 50)
        self.assertEqual(table[7]["equal_single"], 46)
        with self.assertRaises(ValueError):
            graded(data, rows[:-1])
        with self.assertRaises(ValueError):
            graded(data, rows+[rows[0]])

    def test_one_quartet(self):
        data, rows = generated(4)
        cells = graded(data, rows, "wrong")
        for r in g.summarize(data, cells, METHODS, "control"):
            self.assertIsNone(r["gpu_s_correct"])
        for r in g.contrasts(cells, 4, "control", [("control", "draft")]):
            self.assertFalse(r["exact_win"])
            self.assertIsNone(r["correct_cost_saved_pct"])
            self.assertIsNone(r["low"])
        rows[0]["indices"] = [1,2,3,4]
        with self.assertRaises(ValueError):
            graded(data, rows)
