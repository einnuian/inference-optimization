"""CPU checks for seven-token H100 training on multi-turn conversations."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from training.reuse import h100_models as adapter
from training.reuse.compact import Compact, Config
from training.reuse.l40s_spine import DSpine, Preset
from training.reuse.supervision import distill

SMALL = Config(target=16, vocab=37, taps=(0, 2), width=16, heads=2, ffn=32, rank=6, window=4)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(SMALL.vocab, SMALL.target)
        self.layers = nn.ModuleList(nn.Linear(16, 16) for _ in range(3))

    def forward(self, input_ids, **kwargs):
        states = [self.embed(input_ids).cumsum(1)]
        for layer in self.layers:
            states.append(layer(states[-1]))
        return SimpleNamespace(hidden_states=states, last_hidden_state=F.normalize(states[-1], dim=-1))


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace()
        self.model = Decoder()
        self.head = nn.Linear(16, SMALL.vocab, bias=False)

    def get_output_embeddings(self):
        return self.head

    def get_input_embeddings(self):
        return self.model.embed


class ToyDeepSpec(nn.Module):
    """Exercise the real visibility and vocabulary sharing with a tiny backbone."""
    def __init__(self, config, markov):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(SMALL.vocab, 16)
        self.lm_head = nn.Linear(16, SMALL.vocab, bias=False)
        self.target_layer_ids = (0,)
        self.mask_token_id = 36
        self.block_size = 7
        self.markov_head = self.confidence_head = True if markov else None
        self.proj = nn.Linear(16, 16)

    def _forward_backbone(self, noise_embedding, target_hidden_states, attention_mask, **kwargs):
        bank = torch.cat((target_hidden_states, noise_embedding), dim=1)
        return self.proj(attention_mask[:, 0].to(bank.dtype) @ bank)


class ModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.teacher = Teacher().eval().requires_grad_(False)
        self.ids = torch.arange(17)[None]
        self.mask = torch.tensor([[0, 0, 1, 1, 1, 1, 0, 0] + [1] * 9])
        self.starts = torch.tensor([14, 2, 8, 4, 15, 3, 9])
        # First span has 3+1+2 labels. Second span has 2+7+1+7.
        self.labels = 23

    def test_compact_dense_spans_and_every_gradient(self):
        model = Compact(SMALL)
        numerators, masses = [], []
        for first, end in ((2, 6), (8, 17)):
            row = dict(prompt_ids=self.ids[0, :first].tolist(),
                       completion_ids=self.ids[0, first:end].tolist())
            cuts = [a + 1 - first for a in self.starts.tolist() if first <= a < end]
            value, stats = distill(model, self.teacher, row, cuts, "prefix")
            numerators.append(value * stats[7])
            masses.append(stats[7])
        expected = sum(numerators) / sum(masses)
        params = tuple(model.parameters())
        reference = torch.autograd.grad(expected, params)
        for size in (1, 5, 512):
            seen = []
            def record(_module, args, output):
                seen.append((args[0].requires_grad, len(args[0])))
            with self.teacher.head.register_forward_hook(record), patch.object(adapter, "COMPACT_ROWS", size):
                actual = adapter.loss("compact", model, self.teacher, self.ids, self.mask, self.starts, .1)
                gradients = torch.autograd.grad(actual, params)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(gradients, reference, rtol=2e-5, atol=1e-6)
            self.assertEqual([n for grad, n in seen if not grad], [11])
            self.assertEqual(sum(n for grad, n in seen if grad), self.labels)
            self.assertTrue(all(n <= size for grad, n in seen if grad))
        self.assertTrue(all(p.grad is None for p in self.teacher.parameters()))

    def test_compact_512_starts_bfloat16_and_full_length(self):
        teacher = self.teacher.bfloat16()
        with patch.object(adapter.matched_compact, "Compact", return_value=Compact(SMALL)):
            model = adapter.build("compact", teacher, None, None)
        ids = (torch.arange(4096) % 37)[None]
        mask = torch.zeros_like(ids)
        mask[:, -513:] = 1
        starts = torch.arange(3583, 4095)
        row = dict(prompt_ids=ids[0, :3583].tolist(), completion_ids=ids[0, 3583:].tolist())
        expected, _ = distill(model, teacher, row, list(range(1, 513)), "prefix")
        expected.backward()
        reference = self.flat_gradient(model)
        model.zero_grad(set_to_none=True)
        value = adapter.loss("compact", model, teacher, ids, mask, starts, 0.)
        value.backward()
        torch.testing.assert_close(value, expected, rtol=1e-4, atol=1e-5)
        error = (self.flat_gradient(model) - reference).norm() / reference.norm()
        self.assertLess(error.item(), .02)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_spine_uses_seven_predictions_and_normalizes_by_valid_labels(self):
        cfg = Preset(width=16, vocab=37, ffn=32, heads=4, kv_heads=2, taps=(0, 2),
                     layers=2, rank=6, message=4, mask_id=36, slots=8, anchors=512, top_k=4)
        with patch.object(adapter, "Preset", return_value=cfg) as preset:
            model = adapter.build("dspine", self.teacher, None, None)
        preset.assert_called_once_with(slots=8, anchors=512)
        self.assertIsInstance(model, DSpine)
        self.assertEqual(model.head.data_ptr(), self.teacher.head.weight.data_ptr())
        expected = model(self.teacher, self.ids, self.mask, 1., starts=self.starts) / self.labels
        actual = adapter.loss("dspine", model, self.teacher, self.ids, self.mask, self.starts, 1.)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertTrue(torch.isfinite(model.fc.weight.grad).all())

    def test_deepspec_cap_sharing_and_global_reduction(self):
        teacher = self.teacher.bfloat16()

        def configure(target_config, model_args):
            self.assertIs(target_config, teacher.config)
            self.assertEqual(model_args.num_anchors, 512)
            return SimpleNamespace()

        def terms(model, hidden, final, previous, labels, valid):
            self.assertTrue(torch.equal(previous[valid] + 1, labels[valid]))
            return dict(total=hidden[valid].float().square().sum(), count=valid.sum())

        def reduce(model, sums):
            self.assertEqual(sums["count"].item(), self.labels)
            return sums["total"] / sums["count"]

        for method in ("dspark", "dflash"):
            model = adapter._new_deepspec(method, teacher, "toy", SimpleNamespace(), configure,
                                          lambda cfg: ToyDeepSpec(cfg, method == "dspark"))
            self.assertEqual((model.recipe.num_anchors, model.config.num_anchors), (512, 512))
            self.assertEqual(adapter.matched_deepspec.LIMIT, 64)
            self.assertEqual(model.head.data_ptr(), teacher.head.weight.data_ptr())
            self.assertEqual(model.embed_tokens.weight.data_ptr(), teacher.model.embed.weight.data_ptr())
            with patch.object(adapter.matched_deepspec, "_terms", terms), \
                    patch.object(adapter.matched_deepspec, "_reduce", reduce):
                args = (method, model, teacher, self.ids, self.mask, self.starts, .5)
                expected = adapter.loss(*args)
                with patch.object(adapter, "DEEPSPEC_BLOCKS", 2):
                    actual = adapter.loss(*args)
                    torch.testing.assert_close(actual, expected)
                    actual.backward()
                self.assertTrue(torch.isfinite(model.proj.weight.grad).all())

    @staticmethod
    def flat_gradient(model):
        return torch.cat([p.grad.detach().float().flatten() for p in model.parameters() if p.requires_grad])

    @unittest.skipUnless(os.environ.get("HPML_TRAIN_ROOT"), "Requires the pinned DeepSpec checkout")
    def test_pinned_deepspec_matches_single_reply_adapter(self):
        import torch.distributed as dist
        from transformers import Qwen3Config, Qwen3ForCausalLM

        root = Path(os.environ["HPML_TRAIN_ROOT"])
        config = Qwen3Config(vocab_size=96, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=35, num_attention_heads=2, num_key_value_heads=1,
                             head_dim=8, max_position_embeddings=512)
        teacher = Qwen3ForCausalLM(config).bfloat16().eval().requires_grad_(False)
        row = dict(prompt_ids=[9, 5], completion_ids=list(range(1, 42)))
        ids = torch.tensor([row["prompt_ids"] + row["completion_ids"]])
        mask = torch.tensor([[0, 0] + [1] * 41])
        starts = torch.arange(2, 42)
        legacy = adapter.matched_deepspec
        reference_windows = legacy._targets(row, ids, mask, starts)
        torch.testing.assert_close(adapter.windows(mask, starts), reference_windows)

        with tempfile.TemporaryDirectory() as tmp:
            dist.init_process_group("gloo", rank=0, world_size=1,
                                    init_method=(Path(tmp) / "rendezvous").as_uri())
            try:
                for method in ("dspark", "dflash"):
                    with self.subTest(method=method):
                        model = adapter.build(method, teacher, root, tmp)
                        model.mask_token_id = 95
                        self.assertEqual((model.recipe.num_anchors, model.config.num_anchors), (512, 512))
                        torch.manual_seed(7)
                        expected = legacy.loss(model, teacher, row, ids, mask, starts)
                        expected.backward()
                        reference = self.flat_gradient(model)
                        model.zero_grad(set_to_none=True)
                        torch.manual_seed(7)
                        actual = adapter.loss(method, model, teacher, ids, mask, starts, .5)
                        actual.backward()
                        gradients = self.flat_gradient(model)
                        torch.testing.assert_close(actual, expected, rtol=.005, atol=.001)
                        self.assertGreater(F.cosine_similarity(gradients, reference, dim=0).item(), .999)
                        self.assertLess(((gradients - reference).norm() / reference.norm()).item(), .04)
                        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
            finally:
                dist.destroy_process_group()

    def test_reject_invalid_inputs(self):
        for starts in (torch.tensor([1]), torch.tensor([5]), torch.tensor([16]),
                       torch.tensor([3, 3]), torch.tensor([], dtype=torch.long)):
            with self.assertRaises(ValueError):
                adapter.loss("compact", Compact(SMALL), self.teacher, self.ids, self.mask, starts, 0.)
        with self.assertRaises(ValueError):
            adapter.build("other", self.teacher, None, None)
        with self.assertRaises(ValueError):
            adapter.loss("compact", Compact(SMALL), self.teacher.train(), self.ids,
                         self.mask, self.starts, 0.)
