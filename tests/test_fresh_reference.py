"""Check greedy input construction, early stops and divergence at a common prefix."""
from types import SimpleNamespace as NS
from unittest import TestCase

import torch

from training.reuse.fresh_reference import assess, continuation


class Script:
    def __init__(self, choices):
        self.choices = iter(choices)
        self.inputs = []

    def model(self, input_ids, use_cache):
        if use_cache:
            raise AssertionError("Expected a fresh prefix")
        self.inputs.append(input_ids[0].tolist())
        return NS(last_hidden_state=input_ids[..., None])

    def get_output_embeddings(self):
        def scores(last):
            assert last.shape == (1, 1, 1)
            z = torch.zeros(1, 1, 10)
            z[0, 0, next(self.choices)] = 3.
            return z
        return scores


class FreshReferenceTests(TestCase):
    def test_no_later_recorded_ids_or_data_after_stop(self):
        script = Script([4, 5, 6])
        prefix = torch.tensor([1, 2, 3])
        fresh, output = continuation(script, prefix, 7, [6])
        self.assertEqual(script.inputs, [[1, 2, 3], [1, 2, 3, 4], [1, 2, 3, 4, 5]])
        self.assertEqual(prefix.tolist(), [1, 2, 3])
        stats = assess([4, 5, 6], fresh, output, 7, [6])
        self.assertEqual((stats["all_same"], stats["comparable"], stats["score_margin"]), (1, 3, ""))
        changed = assess([4, 6], fresh, output, 7, [6])
        self.assertEqual((changed["first_difference"], changed["matching"], changed["comparable"]),
                         (2, 1, 2))
        self.assertEqual(changed["score_margin"], 3.)

    def test_equal_scores_and_unequal_sequences(self):
        fresh, values = continuation(Script([1, 3]), torch.tensor([2, 3]), 2, [6])
        values[0][2] = 3.
        stats = assess([2, 3], fresh, values, 2, [6])
        self.assertEqual(stats["comparable"], 1)
        self.assertEqual(stats["matching"], 0)
        self.assertEqual(stats["score_margin"], 0.)
        for bad in ([2], [6, 1], [17, 3]):
            with self.assertRaises(ValueError):
                assess(bad, fresh, values, 2, [6])
        with self.assertRaises(ValueError):
            assess([2, 3], [2, 3], values, 2, [6])
        with self.assertRaises(ValueError):
            continuation(Script([]), torch.tensor([1, 3]), 8, [6])
