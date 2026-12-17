"""Fail a replay when any request changes its values, cache writes or argmax."""
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest

import torch

from training.reuse.paired_parity import LENGTHS, WIDTHS, compare, validate


def audit():
    return [dict(prefix=n, owner=i, width=w, first_changed_state=None, identical_logits=True,
                 identical_cache=True, identical_decisions=w)
            for lengths in LENGTHS for w in WIDTHS for i, n in enumerate(lengths)]


class ArithmeticChecks(unittest.TestCase):
    def test_reject_partial_equality_and_missing_owner(self):
        valid = audit()
        validate(valid)
        self.assertEqual(sum(row["width"] for row in valid), 196)
        for k, v in (("owner", 1), ("prefix", 64), ("first_changed_state", 0), ("identical_logits", False),
                     ("identical_cache", False), ("identical_decisions", 0)):
            records = deepcopy(valid)
            records[0][k] = v
            with self.assertRaises(ValueError):
                validate(records)
        with self.assertRaises(ValueError):
            validate(valid[:-1])

    def test_check_changes_below_the_top_logit(self):
        a = NS(logits=torch.tensor([[[1., 2., 3.]]]), hidden_states=[torch.ones(1), torch.zeros(1)])
        b = deepcopy(a)
        b.logits[0, 0, 0] = 0.
        b.hidden_states[1][0] = -1.
        result = compare(a, b, torch.zeros(1), torch.full((1,), float("nan")))
        self.assertEqual(result["identical_decisions"], 1)
        self.assertEqual(result["first_changed_state"], 1)
        self.assertFalse(result["identical_logits"] or result["identical_cache"])
        b.logits[0, 0, 0] = 4.
        self.assertEqual(compare(a, b, torch.ones(1), torch.ones(1))["identical_decisions"], 0)
