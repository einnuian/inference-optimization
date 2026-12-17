from copy import deepcopy
import unittest

from training.reuse.export import metrics
from training.reuse.summarize import analyze, check, compare, parse


def case(key, policy, seconds, prom, rep):
    events = [] if key == "target" else [[3, 0, 1, 0], [2, 1, 2, int(policy == "copy")]]
    return dict(key=key, policy=policy, prompt=prom, repeat=rep, seconds=seconds,
                ids=[3, 5, 7, 8], count=4, events=events,
                rounds=len(events) if events else 3, accepted=int(bool(events)),
                reused=int(policy == "copy"))


class TestSummary(unittest.TestCase):
    def setUp(self):
        self.rows = [case(key, policy, sec, prompt, rep)
                     for prompt in ("a", "b") for rep in range(2)
                     for key, policy, sec in [("target", "serial", 3), ("dspark", "fresh", 2),
                                             ("dspark", "copy", 1)]]
        self.methods = ("target/serial", "dspark/fresh", "dspark/copy")

    def test_time_units_and_pairs(self):
        report = analyze(self.rows, self.methods, 2, 2, 4)
        c = report["by_method"]["dspark/copy"]
        self.assertEqual(c["reused"], 4)
        self.assertEqual(c["fresh_passes"], 4)
        self.assertEqual(c["tokens_per_second"], 4)
        self.assertEqual(c["gpu_seconds_per_1000"], 250)
        self.assertEqual(c["mean_progress"], 1.5)
        self.assertEqual(c["vs_serial"]["raw_rate_ratio"], 3)
        self.assertEqual(c["vs_fresh"]["gpu_time_change_pct"], -50)
        self.assertEqual(c["vs_fresh"]["prompt_bootstrap"], [2., 2.])

    def test_mismatch_retained(self):
        d = parse(self.rows, 4)
        base, copy = d["dspark/fresh"], d["dspark/copy"]
        copy["a", 1]["ids"][1] = 102
        copy["a", 0]["ids"][2] = 103
        r = compare(copy, base)
        self.assertEqual(r["same_ids"], 2)
        self.assertEqual(r["same_prompt_ids"], 1)
        self.assertEqual(r["first_drift_zero_based"], 1)
        self.assertEqual(r["raw_rate_ratio"], 2)
        self.assertFalse(r["all_ids_match"])

    def test_export(self):
        rows = list(metrics(parse(self.rows, 4)))
        self.assertEqual(len(rows), 12)
        self.assertEqual(set(x["prompt"] for x in rows), {1, 2})
        self.assertEqual(sum(x["serial_same"] for x in rows), 12)
        self.assertEqual(sum(x["reused_first_hits"] for x in rows), 4)
        self.assertNotIn("ids", rows[0])
        self.assertTrue(all(x["block_same"] is None for x in rows))

    def test_invalid(self):
        row = deepcopy(self.rows[-1])
        row["events"][1][0] = 3
        with self.assertRaises(ValueError):
            check(row, 4)
        with self.assertRaises(ValueError):
            parse(self.rows*2, 4)
        with self.assertRaises(ValueError):
            analyze(self.rows[:-1], self.methods, 2, 2, 4)
        with self.assertRaises(ValueError):
            analyze(self.rows[3:], self.methods, 2, 2, 4)
