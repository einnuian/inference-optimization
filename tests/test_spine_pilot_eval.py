"""Check that pilot diagnostics use only confirmed Qwen context and generated IDs."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from training.reuse.l40s_spine import DSpine, Preset
from training.reuse.spine_pilot_eval import evaluate
from training.reuse.supervision import selection, validation_cut


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.eye(8))
        self.head = nn.Linear(8, 8, bias=False)
        self.head.weight.data.copy_(torch.eye(8).roll(1, 0))
        self.inputs = []

    def get_input_embeddings(self):
        return self.emb

    def get_output_embeddings(self):
        return self.head

    def model(self, input_ids, **kwargs):
        self.inputs.append(input_ids[0].tolist())
        h = self.emb(input_ids)
        return SimpleNamespace(hidden_states=(h, h), last_hidden_state=h, past_key_values=())


class PilotEvalTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        cfg = Preset(width=8, vocab=8, ffn=16, heads=2, kv_heads=1, taps=(0,),
                     layers=2, rank=3, message=2, mask_id=7, slots=4, top_k=3)
        self.teacher = Teacher().eval()
        self.model = DSpine(self.teacher, "cpu", cfg)
        self.rows = [dict(id=str(i), prompt_ids=[0, 1], completion_ids=[2]*8)
                     for i in range(6)]

    def test_suffix_is_hidden_and_selection_is_reproducible(self):
        result = evaluate(self.model, self.teacher, self.rows, 4)
        json.dumps(result)
        self.assertTrue(self.model.training)
        self.assertFalse(self.teacher.training)
        self.assertEqual(result["windows"], 4)
        self.assertEqual(result["width"], 3)
        self.assertTrue(1 <= result["distinct_blocks"] <= 4)
        expected = []
        for index in selection(self.rows, 128)[:4]:
            row = self.rows[index]
            cut, = validation_cut(row, index)
            prefix = row["prompt_ids"] + row["completion_ids"][:cut]
            expected.append(prefix[:-1])
            expected.extend([[prefix[-1]+j] for j in range(min(3, 8-cut))])
            row["completion_ids"][cut:] = [6]*(8-cut)
        self.assertEqual(self.teacher.inputs, expected)
        self.assertEqual(evaluate(self.model, self.teacher, self.rows, 4), result)
        for row in self.rows:
            row["prompt_ids"][0] = 3
        changed = evaluate(self.model, self.teacher, self.rows, 4)
        self.assertNotEqual(changed["panel_sha256"], result["panel_sha256"])

    @patch("training.reuse.spine_pilot_eval.validation_cut", return_value=[0])
    @patch("training.reuse.spine_pilot_eval._propose")
    def test_first_disagreement_eos_and_diversity(self, propose, cuts):
        # Qwen predicts [2, 3, 4]. A match after a mismatch earns no credit.
        propose.side_effect = [torch.tensor(t) for t in ([2, 0, 4], [2, 0, 4], [0, 3, 4], [2, 3, 4])]
        result = evaluate(self.model, self.teacher, self.rows, 4)
        self.assertEqual(result["first"], [3, 4])
        self.assertEqual(result["both"], [1, 4])
        self.assertEqual(result["mean"], 1.25)
        self.assertEqual(result["distinct_blocks"], 3)
        propose.side_effect = [torch.tensor([2, 3, 4])]
        with patch("training.reuse.spine_pilot_eval.EOS", [2]):
            result = evaluate(self.model, self.teacher, self.rows, 1)
        self.assertEqual((result["mean"], result["possible"]), (1, 1))

    def test_bounds_and_mode_restoration(self):
        for n in (0, 7, 129):
            with self.assertRaises(ValueError):
                evaluate(self.model, self.teacher, self.rows, n)
        self.teacher.head.weight.data.fill_(float("nan"))
        with self.assertRaisesRegex(ValueError, "Nonfinite Qwen"):
            evaluate(self.model, self.teacher, self.rows, 1)
        self.assertTrue(self.model.training)
        self.assertFalse(self.teacher.training)
