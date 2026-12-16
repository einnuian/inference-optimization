"""Verify depth-dependent ranking comparisons on the same question at two lengths."""
import unittest
from pathlib import Path
from unittest.mock import patch

from test_route_study import specimen
from training.reuse import rank31_cpu as m


class Factorial(unittest.TestCase):
    def test_bounds(self):
        row = specimen(9, 47, 31)
        out = m.measure(row)
        for key in ("original", "half"):
            self.assertEqual(row.limits[key], out[key])
        self.assertLessEqual(out["switch_four"], out["switch"])
        row.limits["original"] += 1
        with self.assertRaises(ValueError):
            m.measure(row)

    def test_paired_change(self):
        def group(call):
            return [dict(prompt=i, stratum=i%4, **{k: call if k == "half" else 10
                         for k in (*m.KEYS, "switch", "switch_four")}) for i in range(24)]
        w = m.resample([i%4 for i in range(24)])
        observed = m.effects(group(9), group(11), w)[1]
        self.assertEqual((observed["short_pct"], observed["full_pct"]), (10., -10.))
        for k in ("change_pp", "low_pp", "high_pp"):
            self.assertAlmostEqual(observed[k], -20.)
        for data in (group(10)[1:], group(10)[::-1], group(0)):
            with self.assertRaises(ValueError):
                m.effects(group(9), data, w)

    def test_repeated_measurements(self):
        meta = {"sha256": m.SOURCE["controlled/timing.jsonl"]}
        rows = [dict(index=i, repeat=j, method="dspine/"+k, ids=[1, 2, 3], trace="t",
                     rounds=2, seconds=.3+j) for i in range(24) for k in m.SCALES for j in (0, 1)]
        with (patch.object(m, "read", return_value=meta), patch.object(m, "checked_lines", return_value=rows)):
            result = m.archived(Path("test"))
            self.assertEqual(result[3]["gpu_original"], 2)
            self.assertAlmostEqual(result[3]["seconds_cut"], 1.6)
            rows[1]["ids"] = [1, 4, 3]
            with self.assertRaises(ValueError):
                m.archived(Path("test"))
            rows.pop(1)
            with self.assertRaises(ValueError):
                m.archived(Path("test"))
