"""Qualify serial-reference and block-verifier projection policies on a known BF16 tie."""
import importlib.util
import itertools
import os
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from test_reserve_b import small
from test_reserve_responses import CachedTarget, PlannedDraft
from training.measure_reserve_responses import target_projection_math
from training.reserve_b import draw
from training.reserve_logit_drift import measure_drift
from training.reserve_response import FP32OutputProjection, configure_target_heads, qwen_response, reserve_response
from training.reserve_teacher import QwenBranchTeacher
from training.sampling_correction import verify_logits


class TargetProjectionTests(unittest.TestCase):
    def setUp(self):
        self.config = small()
        self.target = CachedTarget(self.config).to(torch.bfloat16).eval().requires_grad_(False)
        # Every token has the same two competing scores: 1 and 1 + 2**-9.
        last = self.target.model.layers[-1]
        last.weight.zero_()
        last.bias.zero_()
        last.bias[0], last.bias[1] = 1., 2.**-9
        self.target.head.weight.zero_()
        self.target.head.weight[:2, 0] = 1.
        self.target.head.weight[1, 1] = 1.
        self.prompt = [2, 3, 4]

    def options(self, cap=9):
        return dict(cap=cap, mode="greedy", temperature=1., eos=set(),
                    generator=torch.Generator().manual_seed(31))

    def test_chunked_scores_use_fp32_under_autocast_and_preserve_stored_weights(self):
        native = torch.nn.Linear(3, 5, bias=True).to(torch.bfloat16)
        x = torch.randn(2, 3, dtype=torch.bfloat16)
        projected = FP32OutputProjection(native)
        projected.chunk_size = 2
        expected = F.linear(x.float(), native.weight.float(), native.bias.float())
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            actual = projected(x)
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(native.weight.dtype, torch.bfloat16)
        self.assertEqual(native.bias.dtype, torch.bfloat16)

    def test_default_target_and_adapter_identity(self):
        reference, teacher = configure_target_heads(self.target, self.config)
        self.assertIs(reference, self.target)
        self.assertIs(type(teacher), QwenBranchTeacher)
        for keyword in ("verifier_head", "reference_head"):
            with self.assertRaisesRegex(ValueError, "native or fp32"):
                configure_target_heads(self.target, self.config, **{keyword: "fp16"})

    def test_fp32_math_is_scoped_to_the_benchmark_and_restored_after_failure(self):
        initial = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("medium")
            with target_projection_math("native", "native") as native:
                self.assertEqual(native["effective_precision"], "medium")
            with self.assertRaisesRegex(RuntimeError, "test failure"), patch.dict(os.environ, {"TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "0"}):
                with target_projection_math("native", "fp32") as projected:
                    self.assertEqual(projected["previous_precision"], "medium")
                    self.assertEqual(projected["effective_precision"], "highest")
                    self.assertFalse(projected["effective_allow_tf32"])
                    raise RuntimeError("test failure")
            self.assertEqual(torch.get_float32_matmul_precision(), "medium")
            with patch.dict(os.environ, {"TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "1"}):
                with self.assertRaisesRegex(RuntimeError, "process override"), target_projection_math("fp32", "fp32"):
                    pass
            self.assertEqual(torch.get_float32_matmul_precision(), "medium")
        finally:
            torch.set_float32_matmul_precision(initial)

    def test_every_head_pair_and_first_token_policy_across_complete_responses(self):
        original_head = self.target.head
        for ref, verifier, first in itertools.product(("native", "fp32"), ("native", "fp32"),
                                                      ("direct", "speculative")):
            with self.subTest(reference=ref, verifier=verifier, first=first):
                reference, teacher = configure_target_heads(self.target, self.config,
                                                            reference_head=ref, verifier_head=verifier)
                self.assertIs(reference.model, self.target.model)
                serial_id, block_id = int(ref == "fp32"), int(verifier == "fp32")
                qwen = qwen_response(reference, self.prompt, **self.options())
                # Propose the configured verifier's top token; a bonus also comes from its head.
                draft = PlannedDraft([[block_id] * 3] * 9)
                reserve = reserve_response(draft, teacher, self.prompt, first_token_mode=first,
                                           **self.options())
                self.assertEqual(qwen["completion_ids"], [serial_id] * 9)
                start = [serial_id] if first == "direct" else []
                self.assertEqual(reserve["completion_ids"], start + [block_id] * (9 - len(start)))
                self.assertIsNone(teacher.cache)
                self.assertIs(self.target.head, original_head)
                self.assertEqual(self.target.head.weight.dtype, torch.bfloat16)

    def test_fp32_verification_corrects_a_native_tie_and_restores_reference_after_failure(self):
        reference, teacher = configure_target_heads(self.target, self.config, verifier_head="fp32")
        reserve = reserve_response(PlannedDraft([[0] * 3] * 5), teacher, self.prompt, **self.options(5))
        self.assertEqual(reserve["completion_ids"], [1] * 5)
        self.assertTrue(all(row["corrections"] == 1 for row in reserve["rounds"]))
        anchor, _ = teacher.begin(self.prompt)
        teacher.verify(anchor, torch.tensor([1]))
        with self.assertRaisesRegex(RuntimeError, "awaits commit"):
            teacher.verify(anchor, torch.tensor([1]))
        self.assertIs(teacher.target, reference)
        teacher.finish()

    def test_stochastic_first_draw_and_rejection_receive_their_configured_full_vocabulary_laws(self):
        _, teacher = configure_target_heads(self.target, self.config, verifier_head="fp32")
        options = dict(self.options(2), mode="stochastic", temperature=.5)
        with patch("training.reserve_response.draw", wraps=draw) as first, \
             patch("training.reserve_response.verify_logits", wraps=verify_logits) as verify:
            reserve_response(PlannedDraft([[0]]), teacher, self.prompt, first_token_mode="direct", **options)
        first_logits = first.call_args.args[0]
        branch_logits = verify.call_args.args[2]
        self.assertEqual(first_logits.shape, (self.config.vocab,))
        self.assertEqual(branch_logits.shape, (2, self.config.vocab))
        self.assertEqual(first_logits[:2].tolist(), [2., 2.])
        self.assertEqual(branch_logits[:, :2].tolist(), [[2., 2. + 2.**-8]] * 2)

    def test_response_and_drift_pass_target_embeddings_to_the_conditioned_draft(self):
        class EmbeddingDraft(PlannedDraft):
            def propose(self, rows, anchor, mode, generator, eos, *, embed_tokens):
                self.anchor_embedding = embed_tokens(anchor)
                return super().propose(rows, anchor, mode, generator, eos)

        _, teacher = configure_target_heads(self.target, self.config, verifier_head="fp32")
        for operation in (reserve_response, measure_drift):
            draft = EmbeddingDraft([[1]])
            draft.c.prefix_residual = "conditioned"
            operation(draft, teacher, self.prompt, **self.options(1))
            torch.testing.assert_close(draft.anchor_embedding, teacher.embed(self.prompt[-1]))

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "requires Transformers")
    def test_qwen_wrapper_shares_backbone_and_preserves_native_reference(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        c = self.config
        model = Qwen3ForCausalLM(Qwen3Config(hidden_size=c.target_width, intermediate_size=32,
            num_hidden_layers=5, num_attention_heads=4, num_key_value_heads=2, head_dim=4,
            vocab_size=c.vocab, max_position_embeddings=128)).to(torch.bfloat16).eval().requires_grad_(False)
        ids = torch.tensor([self.prompt])
        before = model(input_ids=ids, logits_to_keep=1).logits
        fp32, teacher = configure_target_heads(model, c, reference_head="fp32", verifier_head="fp32")
        self.assertIs(fp32.model, model.model)
        self.assertIs(teacher.backbone, model.model)
        hidden = model.model(input_ids=ids).last_hidden_state[:, -1:]
        expected = F.linear(hidden.float(), model.get_output_embeddings().weight.float())
        torch.testing.assert_close(fp32(input_ids=ids, logits_to_keep=1).logits, expected)
        torch.testing.assert_close(model(input_ids=ids, logits_to_keep=1).logits, before, atol=0, rtol=0)
