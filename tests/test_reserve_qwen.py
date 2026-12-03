"""Exercise actual Hugging Face Qwen cache semantics without pretrained weights."""
import importlib.util
import unittest

import torch

from training.reserve_b import ReserveB, ReserveConfig
from training.reserve_rollout import train_cycle
from training.reserve_teacher import QwenBranchTeacher


@unittest.skipUnless(importlib.util.find_spec("transformers"), "requires Transformers")
class QwenIntegrationTests(unittest.TestCase):
    def test_branch_logits_cache_crop_and_greedy_output(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        torch.manual_seed(42)
        torch.set_num_threads(1)
        c = ReserveConfig(width=24, ffn=48, target_width=32, n_query=4, n_kv=2, head_dim=8,
                          vocab=63, rank=16, summary=4, shortlist=5, taps=3, window=3,
                          refresh_layers=(0, 1, 2, 3, 4), recurrent_layer=2)
        target = Qwen3ForCausalLM(Qwen3Config(
            hidden_size=32, intermediate_size=64, num_hidden_layers=6, num_attention_heads=4,
            num_key_value_heads=2, head_dim=8, vocab_size=63, max_position_embeddings=128))
        teacher = QwenBranchTeacher(target, c)
        prompt = [1, 17, 3, 9]
        teacher.begin(prompt)
        ids = torch.tensor([4, 5, 6])
        branch = teacher.verify(prompt[-1], ids)
        original = target(input_ids=torch.tensor([prompt + ids.tolist()])).logits[0, -4:]
        torch.testing.assert_close(branch, original, rtol=1e-5, atol=1e-6)
        feedback = teacher.commit(1, True)
        self.assertEqual(teacher.native(4, None)[0].shape[-2], len(prompt) + 1)
        self.assertEqual(feedback.shape, (3, 2, 32))
        teacher.finish()
        result = train_cycle(ReserveB(c), teacher, prompt, generator=torch.Generator().manual_seed(42))
        result.loss.backward()
        self.assertEqual(result.queries, [16, 16, 16, 7])
        autoregressive = list(prompt)
        for _ in result.emitted:
            prediction = target(input_ids=torch.tensor([autoregressive])).logits[0, -1]
            autoregressive.append(int(prediction.argmax()))
        self.assertEqual(result.emitted, autoregressive[len(prompt):])
