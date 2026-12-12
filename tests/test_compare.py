from copy import deepcopy
import unittest

from training.reuse.compare import SERIAL, contrast, parse, ratio


def table():
    return [dict(job=31, prompt=i, repeat=j, method=arm, seconds=i*(1+j/3)*w,
                 output_tokens=25, verifier_steps=12*w,
                 serial_same=1, native_same=int(i <= 20))
            for i in range(1, 31) for j in range(2)
            for arm, w in (("test/tree", 1), (SERIAL, 2))]


class TestCompare(unittest.TestCase):
    def test_paired_cost_and_development_roles(self):
        for panel, n in (("first", 10), ("additional", 20), ("all", 30)):
            results = contrast(*parse(table()), SERIAL, panel)
            r = next(x for x in results if x["method"] == "test/tree")
            self.assertEqual((r["requests"], r["groups"], r["faster_prompts"]), (2*n, 10, n))
            self.assertEqual((r["speedup"], r["low"], r["high"]), (2., 2., 2.))
            self.assertEqual((r["break_even_ratio"], r["progress"]), (2., 2.))
            self.assertEqual(r["gpu_time_saved_pct"], 50.)
            if panel == "additional":
                self.assertEqual(r["native_matches"], 20)

    def test_resample_benchmarks_with_all_their_prompts(self):
        r = ratio([1, 2, 1, 2], [2, 1, 2, 1], [0, 0, 1, 1])
        self.assertEqual((r["ratio"], r["low"], r["high"]), (1., 1., 1.))
        self.assertEqual((r["wins"], r["ties"]), (2, 0))
        with self.assertRaises(ValueError):
            ratio([1, 2], [1, 0], [1, 2])

    def test_divergence_disables_comparison(self):
        data = table()
        data[0]["serial_same"] = 0
        rows = contrast(*parse(data), SERIAL)
        test = next(x for x in rows if x["method"] == "test/tree")
        self.assertEqual(test["serial_matches"], 59)
        self.assertEqual(test["speedup"], "")
        self.assertGreater(test["tokens_per_second"], 0)
        with self.assertRaises(ValueError):
            contrast(*parse(data), "test/tree")

    def test_reject_corrupt_mixed_and_incomplete_inputs(self):
        rows = table()
        for key, value in (("output_tokens", 24), ("job", 32), ("seconds", float("nan")),
                           ("repeat", 5), ("serial_same", 2)):
            bad = deepcopy(rows)
            bad[0][key] = value
            with self.assertRaises(ValueError):
                parse(bad)
        for subset in (rows+rows[:1], rows[1:], [], rows[:-2]):
            with self.assertRaises(ValueError):
                parse(subset)
