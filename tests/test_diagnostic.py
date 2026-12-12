"""A second prediction with the saved predecessor need not extend a usable prefix."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

import torch
from torch.nn import functional as F

from training.reuse.decode import Block
from training.reuse.diagnostic import groups, hit_length, repair_teacher, score


class Diagnostics(unittest.TestCase):
    def test_groups_are_distinct_from_original(self):
        rows = [dict(group_id=i//2) for i in range(20)]
        samples = groups(rows, 4, 5)
        old = {rows[i]["group_id"] for p, i in samples if p == "selection"}
        new = {rows[i]["group_id"] for p, i in samples if p == "additional"}
        self.assertEqual(len(new), 5)
        self.assertFalse(old & new)
        with self.assertRaises(ValueError):
            groups(rows, 4, 10)

    def test_recompute_after_first_mismatch_and_stop(self):
        cache = Mock()
        prefix = NS(last_hidden_state=torch.zeros(1, 3, 7), past_key_values=cache)
        seen = []
        def step(input_ids, past_key_values, use_cache):
            seen.append(int(input_ids.item()))
            return NS(last_hidden_state=F.one_hot(input_ids+1, 7).float(), past_key_values=cache)
        target = NS(model=step, get_output_embeddings=lambda: lambda y: y)
        actual = repair_teacher(target, prefix, 12, [1, 2, 2, 2, 2], [1, 3, 4, 0, 0], {5})
        cache.crop.assert_called_once_with(14)
        self.assertEqual(seen, [3, 4])
        self.assertEqual(actual, [1, 3, 4, 5])

    def test_cannot_count_hits_after_first_rejection(self):
        gold = torch.tensor([1, 4])
        logits = F.one_hot(gold, 8).float()
        guesses = torch.tensor([[2, 4]])
        base = F.one_hot(guesses, 8).float()
        row = score(None, Block(guesses, base),
                    dict(previous=torch.tensor([0, 1]), greedy=gold.tolist()), logits)
        self.assertEqual(row["forced"], [0, 1])
        self.assertEqual(row["hits"], 0)
        self.assertEqual(hit_length([1, 2, 3], [1, 2]), 2)
        with self.assertRaises(ValueError):
            hit_length([1], [1, 2])
