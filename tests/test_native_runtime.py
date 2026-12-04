import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from training.export_native import restore_candidate
from training.native_baselines import NativeObjective, PE_CONFIG, peagle_prediction_mask
from training.regenerated_rows import RegeneratedRows, validate_turn
from training.train_native import atomic_save

REV = "a" * 40


def turn(idx=1):
    return dict(id=f"turn-{idx}", conversation_id=f"conv-{idx}", group_id=f"group-{idx}",
                source="fixture", split="train", target_revision=REV, tokenizer_revision=REV,
                prompt_ids=[4, 3], completion_ids=[2, 1], assistant_loss_mask=[0, 0, 1, 1])


class Add(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        return x + self.value


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Add(i) for i in (1, 2, 3)])

    def forward(self, input_ids, **_):
        h = input_ids.float().unsqueeze(-1)
        for layer in self.layers:
            h = layer(h)
        return SimpleNamespace(last_hidden_state=h * 2)


class RuntimeTest(unittest.TestCase):
    def test_index_and_digest(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "train.jsonl"
            data = "".join(json.dumps(turn(i)) + "\n" for i in (2, 1)).encode()
            path.write_bytes(data)
            rows = RegeneratedRows(path, split="train", revision=REV)
            self.assertEqual(rows.sha256, hashlib.sha256(data).hexdigest())
            self.assertEqual(rows[1]["id"], "turn-1")
            self.assertEqual(rows.conversation_count, 2)
            rows.close()
            path.write_bytes(data + data)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                RegeneratedRows(path, split="train", revision=REV)

    def test_reject_data_contamination(self):
        for field, value in [("split", "test"), ("assistant_loss_mask", [1] * 4),
                             ("tokenizer_revision", "b" * 40), ("prompt_ids", [151936]),
                             ("prompt_ids", [42] * 8191)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_turn({**turn(), field:value}, split="train", revision=REV)

    def test_deep_taps_and_target_norm(self):
        model = NativeObjective.__new__(NativeObjective)
        nn.Module.__init__(model)
        model.method = "eagle3"
        model.taps = [0, 2]
        fake = SimpleNamespace(model=Backbone())
        batch = model.features(fake, turn(), "cpu")
        ids = torch.tensor([[4, 3, 2, 1]])
        torch.testing.assert_close(batch["input_ids"], ids)
        torch.testing.assert_close(batch["target_hidden_states"], torch.stack([ids+1, ids+6], -1).float())
        torch.testing.assert_close(batch["target_last_hidden_states"], ((ids+6)*2).unsqueeze(-1).float())
        self.assertFalse(batch["target_last_hidden_states"].requires_grad)
        self.assertFalse(any(layer._forward_hooks for layer in fake.model.layers))

    def test_peagle_predicts_only_within_answer(self):
        for mask, expected in [([0,0,1,1,1], [0,0,1,1,0]), ([0,1], [0,0])]:
            torch.testing.assert_close(peagle_prediction_mask(torch.tensor(mask)), torch.tensor(expected))

    def test_atomic_checkpoint_replacement(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "latest.pt"
            for step in (1, 2):
                atomic_save(path, {"steps":step, "master":torch.tensor([0.125*step])})
            result = torch.load(path, mmap=True, weights_only=True)
            self.assertEqual(result["steps"], 2)
            self.assertEqual(result["master"].item(), .25)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_selected_candidate_restores_only_trainable_values(self):
        model = nn.Linear(1, 1)
        model.bias.requires_grad_(False)
        original_bias = model.bias.detach().clone()
        restore_candidate(model, {"weights":{"weight":torch.tensor([[0.5]])}})
        self.assertEqual(model.weight.item(), .5)
        torch.testing.assert_close(model.bias, original_bias)
        with self.assertRaises(ValueError):
            restore_candidate(model, {"weights":{}})

    def test_released_peagle_capacity(self):
        cfg = json.loads(PE_CONFIG.read_text())
        c = cfg["transformer_layer_config"]
        h, f, n = c["hidden_size"], c["intermediate_size"], c["num_hidden_layers"]
        q, k = c["num_attention_heads"]*c["head_dim"], c["num_key_value_heads"]*c["head_dim"]
        taps = len(cfg["eagle_aux_hidden_state_layer_ids"])
        count = c["vocab_size"]*h + n*3*h*f + n*h*(2*q + 2*k) + h*(q + 2*k)
        count += taps*h*h + (2*n + 2)*h + taps*h
        self.assertEqual(count, 1469632512)
        self.assertEqual(cfg["num_depths"], 7)
