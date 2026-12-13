"""Verify the order and workload of a two-request GPU experiment on the CPU."""
import unittest
from unittest.mock import patch

import torch

from test_paired_decode import Engine
from training.reuse.paired_benchmark import (ARMS, batched, group_record, panel, sequence,
                                             shapes, unpad, verify_warm)
from training.reuse.paired_qwen import PairedQwen


class PairedTimingTests(unittest.TestCase):
    def setUp(self):
        self.data = dict(cap=3, eos=[7, 8], pairs=[[0, 1], [2, 3]], labels=["x", "z", "b", "y"],
                         inputs=[[1], [1, 2], [3], [4]])

    def test_capture_shapes_cover_both_tails(self):
        blocks = list(shapes(Engine()))
        self.assertEqual(len(blocks), 11)
        sizes = {PairedQwen.key(row) for row in blocks}
        for n in (1, 16, 32, 64):
            for k in (0, 1):
                self.assertIn(((k, n, n >= 32),), sizes)
            self.assertEqual(((0, n, n >= 32), (1, n, n >= 32)) in sizes, n < 64)
        for group in blocks:
            for b in group:
                if b.depth is not None:
                    n = b.depth.size(1)
                    self.assertTrue(torch.equal(b.visible[0], torch.ones(n, n, dtype=torch.bool).tril()))

    def test_reversed_group_and_method_order(self):
        seq = list(sequence(self.data, "controlled", None))
        self.assertEqual(len(seq), 4*len(ARMS))
        self.assertEqual(len(set(ARMS)), len(ARMS))
        self.assertEqual([(g, name) for _, g, _, name in seq[:len(seq)//2]],
                         [(g, name) for _, g, _, name in reversed(seq[len(seq)//2:])])
        self.assertEqual(list(sequence(self.data, "sglang/target", 1)),
                         [(1, 1, 0, "sglang/target"), (1, 0, 0, "sglang/target")])

    def test_stops_and_group_duration(self):
        key = (0, 1, 2, "joint/depth31")
        record = group_record(self.data, key, 3., [[7], [5, 2, 3]], {})
        self.assertEqual(record["seconds"], 3.)
        self.assertEqual(record["group"], 1)
        for elapsed, seq in ((0., [[7], [8]]), (float("nan"), [[7], [8]]),
                             (1., [[7]]), (1., [[7, 8], [8]]), (1., [[7], [2]])):
            with self.assertRaises(ValueError):
                group_record(self.data, key, elapsed, seq, {})

    def test_mask_left_padding_and_trim_after_either_stop(self):
        ids, mask = batched([torch.tensor([[7, 2]]), torch.tensor([[4]])], 7)
        self.assertEqual(ids.tolist(), [[7, 2], [7, 4]])
        self.assertEqual(mask.tolist(), [[1, 1], [0, 1]])
        self.assertEqual(unpad([[8, 7, 7], [3, 4, 5]], 3, {7, 8}, 7), [[8], [3, 4, 5]])
        for row in ([8, 8, 7], [4, 8, 3], [3, 2], []):
            with self.assertRaises(ValueError):
                unpad([row], 3, {7, 8}, 7)

    def test_audit_each_control_and_independent_engine(self):
        checks = {name: ["a", "b"] for name in ARMS}
        checks["transformers/batch"] = ["q", "r"]
        verify_warm(checks)
        for key in ("separate/serial", "joint/expand", "successive/chain"):
            with self.assertRaises(ValueError):
                verify_warm(checks | {key: ["b", "a"]})
        del checks["transformers/batch"]
        with self.assertRaises(ValueError):
            verify_warm(checks)

    @patch("training.reuse.paired_benchmark.requests", return_value={})
    def test_follow_up_is_separate(self, _):
        for count in (8, 24):
            for profile in ("width", "dspine-width"):
                data = panel(None, None, count, profile, profile != "width")
                self.assertEqual(sum(data["pairs"], []), list(range(count)))
        for args in ((8, "dspine-width", False), (8, "width", True), (30, "width", False)):
            with self.assertRaises(ValueError):
                panel(None, None, *args)
