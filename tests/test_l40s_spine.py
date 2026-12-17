"""Check the common DSpine objective against independent dense calculations."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from training.reuse.l40s_spine import (DSpine, Preset, blocks, build, loss_statistics, objective_loss,
                                       replacement_probability, transfer_space, visibility)


SMALL = Preset(width=16, vocab=31, ffn=32, heads=4, kv_heads=2, taps=(0, 2), layers=5,
               rank=6, message=4, mask_id=30, slots=5, anchors=8, top_k=4)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(SMALL.width, SMALL.width) for _ in range(3))
        self.embed_tokens = nn.Embedding(SMALL.vocab, SMALL.width)

    def forward(self, input_ids, **kwargs):
        z = self.embed_tokens(input_ids)
        for layer in self.layers:
            z = layer(z)
        return SimpleNamespace(last_hidden_state=F.normalize(z, dim=-1))


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Model()
        self.head = nn.Linear(SMALL.width, SMALL.vocab, bias=False)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.head


class SpineTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_production_dimensions_and_api(self):
        cfg = Preset()
        self.assertEqual((cfg.width, cfg.layers, cfg.ffn, cfg.heads, cfg.kv_heads), (4096, 5, 12288, 32, 8))
        self.assertEqual((cfg.slots, cfg.anchors, cfg.top_k, cfg.rank, cfg.message), (16, 512, 16, 1024, 512))
        self.assertEqual(cfg.taps, (1, 9, 17, 25, 33))
        for name in ["compact", "dspine"]:
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                build(name, Teacher(), None, None, "cpu")
        with self.assertRaisesRegex(ValueError, "compact or dspine"):
            build("unknown", Teacher(), None, None, "cpu")

    def test_spans_stop_at_gap_and_end(self):
        mask = torch.tensor([0, 1, 1, 1, 0, 1, 1, 0, 1, 1])
        positions, keep = blocks(mask, SMALL)
        self.assertEqual(positions[:, 0].tolist(), [1, 2, 5, 8])
        self.assertEqual(positions[keep].tolist(), [2, 3, 3, 6, 9])
        pos, _ = blocks(torch.ones(100), SMALL)
        self.assertEqual(len(pos), SMALL.anchors)
        self.assertTrue((pos[1:, 0] > pos[:-1, 0]).all())
        with self.assertRaisesRegex(ValueError, "consecutive"):
            blocks(torch.tensor([1, 0, 1]), SMALL)

    def test_attention_isolation(self):
        starts = torch.tensor([1, 4])
        visible = visibility(starts, 6, 3)
        for row in range(6):
            block = row // 3
            expected = list(range(starts[block])) + list(range(6 + 3 * block, 7 + row))
            self.assertEqual(visible[row].nonzero().flatten().tolist(), expected)

    def test_pca_and_initial_identity(self):
        target = Teacher()
        net = DSpine(target, "cpu", SMALL)
        vectors = F.normalize(target.head.weight.detach(), dim=-1)
        vectors = vectors - vectors.mean(0)
        _, _, axes = torch.linalg.svd(vectors, full_matrices=False)
        codes, basis = transfer_space(target.head.weight.detach(), SMALL.rank)
        torch.testing.assert_close((axes[:SMALL.rank].flip(0) @ basis.T).abs(), torch.eye(SMALL.rank),
                                   atol=3e-5, rtol=1e-5)
        torch.testing.assert_close(codes.norm(dim=-1), torch.ones(SMALL.vocab))
        z = torch.randn(3, SMALL.slots, SMALL.width)
        c = codes[torch.randint(SMALL.vocab, (3, SMALL.slots))]
        for i in range(SMALL.layers):
            torch.testing.assert_close(net.injection.readouts[i].weight, basis)
            torch.testing.assert_close(net.injection(z, c, i, torch.ones(3, dtype=torch.bool)), z)

    def test_curriculum_uses_true_sender_only_in_first_three_layers(self):
        for step, p in ((0., 0.5), (1 / 6, 0.5), (0.25, 0.25), (1 / 3, 0.), (1., 0.)):
            self.assertAlmostEqual(replacement_probability(step), p)
        inj = DSpine(Teacher(), "cpu", SMALL).injection
        z = torch.randn(2, SMALL.slots, SMALL.width)
        c = F.normalize(torch.randn(2, SMALL.slots, SMALL.rank), dim=-1)
        for i in range(SMALL.layers):
            nn.init.normal_(inj.writes[i].weight)
            actual = inj(z, c, i, torch.tensor([True, False]))
            control = inj(z, c, i, torch.tensor([False, False]))
            torch.testing.assert_close(actual[:, :2], control[:, :2])
            torch.testing.assert_close(actual[1], control[1])
            self.assertEqual(torch.equal(actual[0], control[0]), i >= 3)

    def test_masked_refinement_and_detached_scale_match_dense_gradients(self):
        logits = torch.randn(5, 11, requires_grad=True)
        target = torch.randn_like(logits)
        refined = torch.randn(5, 3, requires_grad=True)
        candidates = logits.detach().argsort(-1, descending=True)[:, :3]
        target[0].scatter_(0, candidates[0], -50.)
        labels = candidates[:, 1].clone()
        labels[1:3] = logits.detach()[1:3].argmin(-1)
        weights = torch.exp(-torch.arange(5) / 7.)
        align = torch.randn(5, requires_grad=True)
        stats = loss_statistics(logits, target, labels, weights, refined, candidates)
        actual = objective_loss(stats, weights, (align * weights).sum(), 0.02)
        ce = -logits.log_softmax(-1)[torch.arange(5), labels]
        l1 = (logits.softmax(-1) - target.softmax(-1)).abs().sum(-1)
        ref_ce = -refined.log_softmax(-1)[:, 1]
        covered = [0, 3, 4]
        ref_l1 = (refined.softmax(-1) - target.gather(1, candidates).softmax(-1)).abs().sum(-1)
        ref = (0.1 * (weights[covered] * ref_ce[covered]).sum() / weights[covered].sum()
               + 0.9 * (weights[1:] * ref_l1[1:]).sum() / weights[1:].sum())
        coefficient = 0.25 * (weights * ce.detach()).sum() / weights.sum()
        expected = ((0.1 * ce + 0.9 * l1 + coefficient * align) * weights).sum() + 5 * ref
        torch.testing.assert_close(actual, expected)
        inputs = (logits, refined, align)
        torch.testing.assert_close(torch.autograd.grad(actual, inputs), torch.autograd.grad(expected, inputs))

    def test_bfloat16_frozen_head_and_real_draft_gradients(self):
        target = Teacher().bfloat16().requires_grad_(False)
        draft = DSpine(target, "cpu", SMALL)
        self.assertNotEqual(draft.head.data_ptr(), target.head.weight.data_ptr())
        self.assertNotEqual(draft.embeddings.data_ptr(), target.get_input_embeddings().weight.data_ptr())
        ids = torch.randint(SMALL.vocab, (1, 10))
        mask = torch.tensor([[0, 0, 1, 1, 1, 0, 1, 1, 1, 1]])
        loss = draft.objective(target, ids, mask, 0.05)
        self.assertEqual(loss.dtype, torch.float32)
        loss.backward()
        for p in draft.parameters():
            self.assertEqual(p.dtype, torch.bfloat16)
            self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(draft.layers[0].mlp.down_proj.weight.grad.norm().item(), 0.)

    def test_chunked_backward_preserves_every_gradient(self):
        target = Teacher().requires_grad_(False)
        net = DSpine(target, "cpu", replace(SMALL, anchors=64), chunk=256)
        self.assertFalse(any(name in net.state_dict() for name in ("head", "embeddings")))
        self.assertFalse(any(module is target for module in net.modules()))
        self.assertEqual(net.embeddings.requires_grad, False)
        self.assertEqual(net.head.requires_grad, False)
        ids = torch.randint(0, SMALL.vocab, (1, 43))
        mask = torch.ones_like(ids)
        mask[:, 8:10] = 0

        def compute():
            net.zero_grad(set_to_none=True)
            torch.manual_seed(77)
            loss = net(target, ids, mask, 0.2)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(p.grad is None for p in target.parameters()))
            self.assertTrue(all(not layer._forward_hooks for layer in target.model.layers))
            return loss.detach(), {name: p.grad.clone() for name, p in net.named_parameters()}

        result, grads = compute()
        self.assertGreater(grads["injection.writes.4.weight"].norm().item(), 0)
        self.assertGreater(grads["layers.0.self_attn.q_proj.weight"].norm().item(), 0)
        net.chunk = 9
        loss, actual = compute()
        torch.testing.assert_close(loss, result)
        torch.testing.assert_close(actual, grads, atol=2e-5, rtol=1e-4)
