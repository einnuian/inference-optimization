"""Check reference identity and isolation across fresh seven-token callbacks."""
import json
import unittest
from unittest.mock import patch

import torch

from test_spine_pilot_eval import Teacher
from training.reuse.artifacts import digest
from training.reuse.compact import Compact, Config
from training.reuse.l40s_spine import DSpine, Preset
from training.reuse.matched_compact import propose
from training.reuse.matched_eval import evaluate, spine_propose
from training.reuse.spine_pilot_eval import evaluate as pilot


class MatchedEvalTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.teacher = Teacher().eval().requires_grad_(False)
        self.model = Compact(Config(target=8, vocab=8, width=8, taps=(0,), window=3,
                                    slots=7, ffn=16, heads=2, layers=1, rank=3))
        self.rows = [dict(id=str(i), prompt_ids=[0, 1], completion_ids=[6]*10) for i in range(7)]

    def test_spine_parity_and_reference_identity_across_drafters(self):
        cfg = Preset(width=8, vocab=8, ffn=16, heads=2, kv_heads=1, taps=(0,),
                     layers=2, rank=3, message=2, mask_id=7, slots=8, top_k=3)
        spine = DSpine(self.teacher, "cpu", cfg)
        original = pilot(spine, self.teacher, self.rows, 5)
        actual = evaluate(spine, self.teacher, self.rows, spine_propose, 5)
        compact = evaluate(self.model, self.teacher, self.rows, propose, 5)
        json.dumps(actual, allow_nan=False)
        for key in ("panel_sha256", "truth_sha256", "possible", "windows", "width"):
            self.assertEqual(compact[key], actual[key])
        for key in original.keys() - {"inference_rule"}:
            self.assertEqual(original[key], actual[key])
        self.assertTrue(spine.training and self.model.training)
        self.assertFalse(self.teacher.training)

    @patch("training.reuse.matched_eval.validation_cut", return_value=[0])
    def test_no_suffix_leaks_or_proposal_feedback(self, cuts):
        def callback(model, teacher, pre, anchor):
            self.assertEqual(pre.hidden_states[0].shape, (1, 1, 8))
            self.assertEqual(anchor.tolist(), [1])
            self.assertFalse(model.training or teacher.training)
            anchor.fill_(7)
            return torch.tensor([2, 0, 4, 5, 6, 7, 0])

        result = evaluate(self.model, self.teacher, self.rows, callback, 2)
        self.assertEqual(self.teacher.inputs, [[i] for i in range(8)]*2)
        self.assertEqual(result["truth_sha256"], digest([[2, 3, 4, 5, 6, 7, 0]]*2))
        self.assertEqual(result["first"], [2, 2])
        self.assertEqual(result["both"], [0, 2])
        self.assertEqual(result["mean"], 1.)
        self.assertEqual(result["distinct_blocks"], 1)
        for row in self.rows:
            row["completion_ids"] = [5]*10
        self.assertEqual(result, evaluate(self.model, self.teacher, self.rows, callback, 2))
        with patch("training.reuse.matched_eval.EOS", [2]):
            short = evaluate(self.model, self.teacher, self.rows, callback, 2)
        self.assertEqual(short["possible"], 2)
        self.assertEqual(short["panel_sha256"], result["panel_sha256"])
        self.assertNotEqual(short["truth_sha256"], result["truth_sha256"])

    def test_reject_bad_proposals_and_restore_training_modes(self):
        for invalid in (torch.arange(6), torch.arange(7).float(), torch.arange(2, 9)):
            with self.assertRaises(ValueError):
                evaluate(self.model, self.teacher, self.rows, lambda *args: invalid, 1)
            self.assertTrue(self.model.training)
            self.assertFalse(self.teacher.training)
        for count in (0, 8, True):
            with self.assertRaises(ValueError):
                evaluate(self.model, self.teacher, self.rows, propose, count)
