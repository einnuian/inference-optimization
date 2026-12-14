"""Check feature alignment and exact native loss tiling on CPU."""
from importlib.util import find_spec
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from training.reuse import l40s_native as native


class Layer(nn.Module):
    def __init__(self, as_tuple):
        super().__init__()
        self.as_tuple = as_tuple

    def forward(self, x):
        return (x + 1,) if self.as_tuple else x + 1


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Layer(True), Layer(False), Layer(False)])
        self.bias = nn.Parameter(torch.tensor(0.0))
        self.fail = False

    def forward(self, input_ids, use_cache, output_hidden_states):
        if use_cache or output_hidden_states:
            raise AssertionError("The feature path should capture only requested layers")
        x = input_ids.float().unsqueeze(-1) + self.bias
        for layer in self.layers:
            out = layer(x)
            x = out[0] if isinstance(out, tuple) else out
        if self.fail:
            raise ValueError("fixture failure")
        return SimpleNamespace(last_hidden_state=10 * x)


class NativeTests(unittest.TestCase):
    def setUp(self):
        self.ids = torch.arange(9).view(1, -1)
        self.mask = torch.tensor([[0, 1, 1, 1, 0, 0, 1, 1, 0]])
        self.teacher = nn.Module()
        self.teacher.model = Backbone()
        self.teacher.head = nn.Linear(8, 8)
        self.cpu = torch.device("cpu")

    def test_deepspec_layer_order_normalization_and_mask(self):
        batch = native._features(self.teacher, [2, 0], self.ids, self.mask, self.cpu)
        self.assertTrue(torch.equal(batch["loss_mask"], self.mask))
        self.assertTrue(torch.equal(batch["target_hidden_states"][..., 0], self.ids + 3))
        self.assertTrue(torch.equal(batch["target_hidden_states"][..., 1], self.ids + 1))
        self.assertTrue(torch.equal(batch["target_last_hidden_states"].squeeze(-1), 10 * (self.ids + 3)))
        self.assertTrue(all(not t.requires_grad for t in batch.values()))
        self.assertTrue(all(not layer._forward_hooks for layer in self.teacher.model.layers))

    def test_peagle_pre_norm_and_separate_answers(self):
        def shift(row):
            self.assertEqual(row["loss_mask"].tolist(), [0, 1, 1, 0, 0, 0, 1, 0, 0])
            return {k: v[:-1] if k == "hidden_states" else v[1:] for k, v in row.items()}

        with patch.dict(sys.modules, {"speculators.models.eagle3.data": SimpleNamespace(shift_batch=shift)}):
            b = native._features(self.teacher, [0, 1], self.ids, self.mask, self.cpu, peagle=True)
        self.assertEqual(b["loss_mask"].tolist(), [[1, 1, 0, 0, 0, 1, 0, 0]])
        self.assertTrue(torch.equal(b["input_ids"], self.ids[:, 1:]))
        self.assertTrue(torch.equal(b["verifier_last_hidden_states"].squeeze(-1), self.ids[:, 1:] + 3))
        self.assertTrue(torch.equal(b["hidden_states"][..., 0], self.ids[:, :-1] + 1))
        self.assertTrue(torch.equal(b["document_ids"], torch.zeros_like(self.ids[:, 1:])))

    def test_hooks_removed_on_teacher_error(self):
        self.teacher.model.fail = True
        with self.assertRaisesRegex(ValueError, "fixture"):
            native._features(self.teacher, [0, 2], self.ids, self.mask, self.cpu)
        self.assertTrue(all(not layer._forward_hooks for layer in self.teacher.model.layers))

    def test_aliases_are_rejected_before_device_transfer(self):
        draft = nn.Linear(8, 8)
        native._validate_independent(draft, self.teacher)
        draft.weight = nn.Parameter(self.teacher.head.weight.detach().T)
        with self.assertRaisesRegex(ValueError, "shares storage"):
            native._validate_independent(draft, self.teacher)

    def test_tiled_kl_value_and_gradient_match_reference(self):
        generator = torch.Generator().manual_seed(13)
        draft = torch.randn(1, 13, 37, generator=generator, requires_grad=True)
        target = torch.randn(1, 13, 37, generator=generator)
        weights = torch.rand(1, 13, generator=generator)

        def kl(x, y):
            return F.kl_div(x.log_softmax(-1), y.softmax(-1), reduction="none").sum(-1)

        direct = kl(draft, target)
        tiled = native._tiled(kl, draft, target, rows=5)
        torch.testing.assert_close(tiled, direct)
        full_grad = torch.autograd.grad(direct, draft, weights)[0]
        tiled_grad = torch.autograd.grad(tiled, draft, weights)[0]
        torch.testing.assert_close(tiled_grad, full_grad)

    def test_wrapper_passes_native_loss_and_owns_only_draft_parameters(self):
        def init(obj, method, teacher, src, snapshot):
            nn.Module.__init__(obj)
            obj.method = method
            obj.taps = [0, 1]
            obj.draft = nn.Linear(2, 1)

        def loss(obj, batch):
            return obj.draft(batch["target_hidden_states"].to(torch.bfloat16)).float().mean()

        reset = SimpleNamespace(reset=lambda: None)
        with patch.object(native, "_sources"), patch.object(native.NativeObjective, "__init__", init), \
                patch.object(native.NativeObjective, "forward", loss), \
                patch.dict(sys.modules, {"deepspec.utils.metrics": reset}):
            model = native.build("eagle3", self.teacher, "snapshot", "root", self.cpu)
            scalar = model(self.teacher, self.ids, self.mask, 0.25)
            scalar.backward()
        self.assertEqual(scalar.ndim, 0)
        self.assertTrue(all(k.startswith("draft.") for k in model.state_dict()))
        self.assertTrue(all(p.grad is None for p in self.teacher.parameters()))
        self.assertTrue(all(p.grad is not None and p.dtype == torch.bfloat16 for p in model.parameters()))

    @unittest.skipUnless(find_spec("speculators"), "Requires the native Speculators environment")
    def test_native_qwen3_attention_and_vocabulary_shapes(self):
        from speculators.models.peagle.config import PEagleSpeculatorConfig
        from speculators.models.peagle.core import PEagleDraftModel

        config = PEagleSpeculatorConfig.from_dict(native._qwen3_peagle_config("Qwen/Qwen3-8B"))
        config.transformer_layer_config._attn_implementation = "simple_flex_attention"
        with torch.device("meta"):
            model = PEagleDraftModel(config)
        self.assertEqual(model.embed_tokens.weight.shape, (151936, 4096))
        self.assertEqual(model.lm_head.weight.shape, (32000, 4096))
        self.assertEqual(model.verifier_lm_head.weight.shape, (32000, 4096))
        self.assertEqual(len(model.layers), 4)
        for layer in model.layers:
            self.assertEqual(layer.self_attn.q_norm.weight.shape, (128,))
            self.assertEqual(layer.self_attn.k_norm.weight.shape, (128,))

    def test_reduced_vocab_uses_assistant_frequencies_and_native_mapping_order(self):
        recorder = {}

        class Draft(nn.Module):
            def __init__(self, cfg):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(1))

            def load_vocab_mappings(self, t2d, d2t):
                recorder["pair"] = (t2d, d2t)

            def load_verifier_weights(self):
                self.assert_mapping = recorder["pair"]

        def mappings(frequencies, draft, target):
            recorder["input"] = frequencies, draft, target
            return "d2t", "t2d"

        def config(raw):
            recorder["raw"] = raw
            return SimpleNamespace(transformer_layer_config=SimpleNamespace())

        mocks = {
            "speculators.models.peagle.config": SimpleNamespace(
                PEagleSpeculatorConfig=SimpleNamespace(from_dict=config)),
            "speculators.models.peagle.core": SimpleNamespace(PEagleDraftModel=Draft),
            "speculators.train.vocab_mapping": SimpleNamespace(build_vocab_mappings_from_distribution=mappings),
        }
        counts = torch.zeros(151936, dtype=torch.long)
        counts[42] = 123
        with patch.object(native, "_sources"), patch.dict(sys.modules, mocks):
            model = native.build("peagle", self.teacher, "snapshot", "root", self.cpu, token_counts=counts)
            with self.assertRaises(ValueError):
                native.build("peagle", self.teacher, "snapshot", "root", self.cpu, token_counts=-counts)
        self.assertEqual(recorder["pair"], ("t2d", "d2t"))
        self.assertEqual(recorder["input"], ({42: 123}, 32000, 151936))
        self.assertEqual(recorder["raw"]["draft_vocab_size"], 32000)
        layers = recorder["raw"]["transformer_layer_config"]
        self.assertEqual(layers["model_type"], "qwen3")
        self.assertEqual(layers["vocab_size"], 151936)
        self.assertEqual(layers["layer_types"], ["full_attention"] * 4)
        self.assertFalse(layers["use_sliding_window"])
        self.assertIsNone(layers["sliding_window"])
        self.assertNotIn("pretraining_tp", layers)
        self.assertNotIn("mlp_bias", layers)
        self.assertEqual(model.taps, [1, 17, 32])
        self.assertEqual(model.cod["num_depths"], 7)
