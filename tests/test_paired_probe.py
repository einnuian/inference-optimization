"""Check termination, control identity and counts for shared verification."""
from copy import deepcopy
import unittest

from test_paired_decode import run
from training.reuse.paired_probe import POLICIES, summarize


class TestPairProbe(unittest.TestCase):
    def test_every_arm_counts_same_request_order(self):
        for policy in POLICIES:
            values = []
            for joint in (False, True):
                pair, n, _ = run(policy, joint)
                info = summarize(pair, n, 35, {32}, policy, joint)
                self.assertEqual(info["finished"], [True, True])
                self.assertEqual(info["tokens"], [2, 31])
                self.assertEqual(info["overlap"], 1)
                values.append(info)
                with self.assertRaises(ValueError):
                    summarize(pair, n, 35, {32}, policy, not joint)
            self.assertEqual(values[0]["calls"], values[1]["calls"]+1)
            for key in ("outputs", "paths", "lengths"):
                self.assertEqual(values[0][key], values[1][key])

    def test_early_ending_and_unused_slots(self):
        pair, n, _ = run("expand", True, cap=3, end=31)
        record = summarize(pair, n, 3, {31}, "expand", True)
        self.assertEqual(record["lengths"], [0, 1])
        self.assertEqual(record["finished"], [True, False])
        for cap, eos, policy in ((4, {31}, "expand"), (3, {30}, "expand"), (3, {31}, "clipped")):
            with self.assertRaises(ValueError):
                summarize(pair, n, cap, eos, policy, True)
        for field, change in enumerate([31, 5, 0, 1]):
            rows = deepcopy(pair)
            rows[1][1][0][field] = change
            with self.assertRaises(ValueError):
                summarize(rows, n, 3, {31}, "expand", True)
