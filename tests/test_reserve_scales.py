import copy
import math
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from training.profile_reserve_scales import allocation, panel, profile_cycle, tensor_stats
from training.reserve_b import ReserveB, ReserveConfig
from training.reserve_rollout import train_cycle
from training.reserve_teacher import QwenBranchTeacher


class ReserveScaleTests(unittest.TestCase):
    def test_stats_and_prefix_panel(self):
        report = tensor_stats(torch.tensor([-3., 4.]))
        self.assertAlmostEqual(report["rms"], math.sqrt(12.5))
        self.assertEqual(report["max_abs"], 4)
        with self.assertRaises(FloatingPointError):
            tensor_stats(torch.tensor([float("nan")]))
        rows = [{"id": str(i), "prompt_ids": [1] * (i + 2), "completion_ids": [2] * 8} for i in range(10)]
        chosen, eligible = panel(rows, 3, 7)
        self.assertEqual(eligible, 6)
        self.assertEqual(len(panel(rows, 16, 7)[0]), 6)
        self.assertEqual(len({r[2] for r in chosen}), 3)
        self.assertTrue(all(2 <= r[0] <= 7 for r in chosen))
        self.assertEqual(chosen, panel(rows, 3, 7)[0])

    def test_allocation_rejects_two_devices(self):
        with patch.object(torch.cuda, "device_count", return_value=2), self.assertRaises(RuntimeError):
            allocation()

    def test_hooks_preserve_actual_qwen_outputs_and_gradients(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        c = ReserveConfig(width=24, ffn=48, target_width=32, n_query=4, n_kv=2, head_dim=8,
                          vocab=63, rank=16, summary=4, shortlist=5, taps=3, window=3,
                          refresh_layers=(0, 1, 2, 3, 4), recurrent_layer=2)
        target = Qwen3ForCausalLM(Qwen3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=6,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=8, vocab_size=63, max_position_embeddings=128))
        teacher = QwenBranchTeacher(target, c)
        model = ReserveB(c)
        initial = copy.deepcopy(model.state_dict())
        prompt = [1, 17, 3, 9]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            baseline = train_cycle(model, teacher, prompt, generator=torch.Generator().manual_seed(42))
        baseline.loss.backward()
        expected = {}
        for name, parameter in model.named_parameters():
            if parameter.grad is not None:
                group = name.split(".")[0]
                expected[group] = expected.get(group, 0.) + float(torch.linalg.vector_norm(parameter.grad.double())) ** 2
        result = profile_cycle(model, teacher, prompt, seed=42, mode="greedy", eos=[])
        self.assertEqual(result["emitted_tokens"], baseline.emitted)
        self.assertEqual(result["accepted"], baseline.accepted)
        self.assertEqual(result["loss"], float(baseline.loss))
        for name, squared in expected.items():
            self.assertAlmostEqual(result["pre_clip_gradient_l2"][name], math.sqrt(squared), places=6)
        for name, tensor in initial.items():
            self.assertTrue(torch.equal(model.state_dict()[name], tensor))
        names = {r["tensor"] for r in result["activation_events"]}
        self.assertIn("target_layer_5.output", names)
        self.assertIn("rejected_feature_blend", names)
        self.assertEqual({r["phase"] for r in result["activation_events"]}, {"prefill", "F", "R1", "R2", "R3"})
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertIsNone(teacher.cache)
        self.assertEqual(len(model._forward_hooks), 0)


if __name__ == "__main__":
    unittest.main()
