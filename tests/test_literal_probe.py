"""Reconstruct causal history from exactly the sampled validation cut."""
from unittest import TestCase
from unittest.mock import patch

import torch

from training.reuse.artifacts import digest
from training.reuse.literal_probe import MODES, confirmed, check


class ProbeTest(TestCase):
    @patch("training.reuse.literal_probe.validation_cut", return_value=(2,))
    def test_only_confirmed_tokens(self, cut):
        row = dict(id="a", group_id="b", prompt_ids=[3, 8], completion_ids=[5, 6, 2])
        frame = dict(id=digest("a"), greedy=[7], memory=[torch.ones(3, 2)], previous=[6])
        label = dict(id=digest("a"), group=digest("b"), cut=2, length=1, start=3)
        self.assertEqual(confirmed(row, 5, frame, label).tolist(), [3, 8, 5, 6])
        row["completion_ids"][-1] = 13
        self.assertEqual(confirmed(row, 5, frame, label).tolist(), [3, 8, 5, 6])
        for bad in (dict(label, cut=3), dict(label, group="wrong"), dict(label, start=4)):
            with self.assertRaises(ValueError):
                confirmed(row, 5, frame, bad)
        with self.assertRaises(ValueError):
            confirmed(row, 5, dict(frame, previous=[2]), label)

    def test_reject_wrong_votes_and_changed_control(self):
        reference = dict(hits=2, base_hits=1)
        result = {k: dict(mass=0., chain=2, base=1) for k in ("original", *MODES)}
        check(result, reference)
        with self.assertRaises(ValueError):
            check(result, dict(reference, hits=1))
        result["learned-next"]["mass"] = .4
        with self.assertRaises(ValueError):
            check(result, reference)
