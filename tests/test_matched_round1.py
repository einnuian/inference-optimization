"""Check Compact's H100 data order against the first-round native protocol."""
from types import SimpleNamespace
import unittest

import torch

from training.reuse import matched_round1 as match


class MatchOrder(unittest.TestCase):
    def test_two_native_permutations(self):
        actual = match.dspark_updates.order()[:match.TURNS]
        expected = []
        for seed in (42, 43):
            perm = torch.randperm(18618, generator=torch.Generator().manual_seed(seed)).tolist()
            expected.extend(perm[:18432])
        self.assertEqual(actual, expected)
        self.assertEqual(match.EPOCH_ENDS, (2304, 4608))

    def test_count_receipts(self):
        lengths = [(4, 2), (7, 5), (12, 7), (30, 21)]
        def row(i, total, answers):
            return dict(step=i, training_work=dict(turn_exposures=2, teacher_backbone_calls=2,
                        input_tokens=total, teacher_token_rows=total, assistant_input_tokens=answers))
        receipts = [row(1, 16, 9), row(2, 37, 26)]
        order = [2, 0, 3, 1]
        self.assertEqual(match.compare_batches(lengths, order, receipts, 2), 53)
        with self.assertRaises(ValueError):
            match.compare_batches(lengths, sorted(order), receipts, 2)
        with self.assertRaises(ValueError):
            match.compare_batches(lengths, order, receipts[:1], 2)
        receipts[1]["training_work"]["assistant_input_tokens"] += 1
        with self.assertRaises(ValueError):
            match.compare_batches(lengths, order, receipts, 2)

    def test_recipe(self):
        args = dict(gpu="H100-PCIe", limit=4608, mode="prefix", turns_per_update=8,
                    anchors=64, sampler="matched", chunk=64, dspark_recipe=False)
        match.validate(SimpleNamespace(**args))
        for name, value in (("gpu", "L40S"), ("mode", "uniform"), ("limit", 2304), ("gate", "token"),
                            ("dspark_recipe", True), ("turns_per_update", 512), ("anchors", 512)):
            with self.subTest(name=name), self.assertRaises(ValueError):
                match.validate(SimpleNamespace(**{**args, name: value}))
