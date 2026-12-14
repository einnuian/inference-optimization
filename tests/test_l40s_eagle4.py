"""Small exact references for the recurrent EAGLE-4 loss on CPU."""
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from training.reuse.l40s_eagle4 import Eagle4, _local_attention, build


def config():
    return SimpleNamespace(hidden_size=16, vocab_size=29, num_hidden_layers=12,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=4,
                           intermediate_size=32, rms_norm_eps=1e-6, rope_theta=1e6)


class Backbone(nn.Module):
    """A deterministic causal prefix encoder for the token alignment fixture."""
    def __init__(self, c):
        super().__init__()
        self.embedding = nn.Embedding(c.vocab_size, c.hidden_size)
        self.depth = c.num_hidden_layers

    def forward(self, input_ids, **kwargs):
        x = self.embedding(input_ids).cumsum(1)
        h = [x] + [x.roll(i, dims=-1) for i in range(self.depth)]
        return SimpleNamespace(hidden_states=h, last_hidden_state=h[-1])


class Reference(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = config()
        self.model = Backbone(self.config)
        self.lm_head = nn.Linear(16, 29, bias=False)

    def get_input_embeddings(self):
        return self.model.embedding


class Eagle4Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(27)
        self.teacher = Reference()
        self.draft = build("eagle4", self.teacher, None, None, torch.device("cpu"))
        self.ids = torch.tensor([[7, 2, 6, 1, 2, 9, 5, 0, 2, 3]])
        self.mask = torch.tensor([[0, 0, 1, 1, 0, 0, 0, 1, 1, 1]])

    def test_prefix_plus_diagonal_matches_independent_chains(self):
        # At depth two each row sees at most three real keys plus two later keys.
        q = torch.randn(2, 6, 4, requires_grad=True)
        keys = [torch.randn(2, 8 - d, 4, requires_grad=True) for d in range(3)]
        vals = [torch.randn(2, 8 - d, 4, requires_grad=True) for d in range(3)]
        actual = _local_attention(q, keys, vals, window=5, tile=2)
        expected = []
        for t in range(q.size(1)):
            def chain(cache):
                return torch.cat([cache[0][:, max(0, t-2):t+1], cache[1][:, t:t+1], cache[2][:, t:t+1]], 1)
            expected.append(F.scaled_dot_product_attention(q[:, t:t+1], chain(keys), chain(vals)))
        expected = torch.cat(expected, 1)
        torch.testing.assert_close(actual, expected)
        tensors = [q, *keys, *vals]
        for a, b in zip(torch.autograd.grad(actual.sum(), tensors), torch.autograd.grad(expected.sum(), tensors)):
            torch.testing.assert_close(a, b)

    def test_seven_depths_align_multiple_assistant_spans(self):
        teacher, model = self.teacher, self.draft
        self.assertEqual(model.taps, (2, 6, 9))
        with torch.no_grad():
            result = teacher.model(self.ids)
            targets = teacher.lm_head(result.last_hidden_state[0]).softmax(-1)
            h = model.fc(torch.cat([norm(result.hidden_states[t][0, :-2])
                                    for norm, t in zip(model.fc_norm, model.taps)], -1))
            keys, vals, terms = [], [], []
            for d in range(7):
                h = model._step(h[:8-d], teacher.get_input_embeddings()(self.ids[0, d+1:-1]), keys, vals)
                valid = [j for j in range(d+2, 10) if self.mask[0, j]]
                losses = [-targets[j-1] @ model.lm_head(h[j-d-2]).log_softmax(-1) for j in valid]
                terms.append(torch.stack(losses).mean() * 0.8**d)
        loss = model(teacher, self.ids, self.mask, 0)
        torch.testing.assert_close(loss, sum(terms) / sum(.8**d for d in range(7)))
        loss.backward()
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertNotIn("teacher", dict(model.named_modules()))

    def test_frozen_second_stage_and_checkpoint_resume(self):
        head = Eagle4(config(), candidate=True, rank=4)
        with self.assertRaises(RuntimeError):
            head(self.teacher, self.ids, self.mask, 0)
        with self.assertRaises(ValueError):
            head.load_stage1(head.state_dict())
        head.load_stage1(self.draft.state_dict())
        with torch.no_grad():
            u, s, vh = torch.linalg.svd(self.draft.lm_head.weight, full_matrices=False)
            factors = head.efficient_lm_head.weight @ head.efficient_lm_head_down_proj.weight
            torch.testing.assert_close(factors, (u[:, :4] * s[:4]) @ vh[:4], atol=2e-6, rtol=1e-4)
        loss = head(self.teacher, self.ids, self.mask, 0.5)
        self.assertGreater(loss.item(), 0)
        loss.backward()
        gradients = {k for k, p in head.named_parameters() if p.grad is not None}
        self.assertEqual(gradients, {"efficient_lm_head.weight", "efficient_lm_head_down_proj.weight"})
        clone = Eagle4(config(), candidate=True, rank=4)
        clone.load_state_dict(head.state_dict())
        torch.testing.assert_close(clone(self.teacher, self.ids, self.mask, 0.5), loss)

    def test_full_rank_recovers_draft_distribution(self):
        head = Eagle4(config(), candidate=True, rank=16)
        head.load_stage1(self.draft.state_dict())
        self.assertLess(abs(head(self.teacher, self.ids, self.mask, 0.0).item()), 1e-6)

    def test_reject_invalid_or_empty_supervision(self):
        with self.assertRaises(ValueError):
            self.draft(self.teacher, self.ids, self.mask * 0, 0)
        with self.assertRaises(ValueError):
            self.draft(self.teacher, self.ids, self.mask[:, :-1], 0)
        with self.assertRaises(ValueError):
            build("eagle3", self.teacher, None, None, "cpu")
