from types import SimpleNamespace as NS
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from training.reuse.graphdraft import GraphDraft, layout, pattern_for
from training.reuse.static import rotate


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = NS(head_dim=4, num_key_value_heads=2)
        self.fc = nn.Linear(32, 16, False)
        self.hidden_norm = nn.RMSNorm(16, eps=1e-6)
        self.embed_tokens = nn.Embedding(41, 16)
        self.target_layer_ids = (0, 2)
        self.mask_token_id = 40
        self.markov_head = None
        self.layers = nn.ModuleList()
        self.norm = nn.RMSNorm(16, eps=1e-6)
        self.head = nn.Linear(16, 41, False)
        for _ in range(2):
            layer = nn.Module()
            a = layer.self_attn = nn.Module()
            a.sliding_window = None
            a.q_proj = nn.Linear(16, 16, False)
            a.k_proj = nn.Linear(16, 8, False)
            a.v_proj = nn.Linear(16, 8, False)
            a.o_proj = nn.Linear(16, 16, False)
            a.q_norm, a.k_norm = nn.RMSNorm(4), nn.RMSNorm(4)
            layer.mlp = nn.Sequential(nn.Linear(16, 24), nn.SiLU(), nn.Linear(24, 16))
            layer.input_layernorm = nn.RMSNorm(16)
            layer.post_attention_layernorm = nn.RMSNorm(16)
            self.layers.append(layer)

    def rotary_emb(self, weight, positions):
        phase = positions.float()[..., None] * torch.tensor([1., .01, 1., .01])
        return phase.cos(), phase.sin()

    def compute_logits(self, x):
        self.logits = self.head(x)
        return self.logits


def independent(model, features, anchor, pattern):
    """Recompute the history and repeat the KV heads over the exact request length."""
    n, d = features.size(1), pattern.size(0)
    memory = model.hidden_norm(model.fc(features))
    ids = torch.full((1, d), model.mask_token_id)
    ids[:, 0] = anchor
    x = model.embed_tokens(ids)
    cos, sin = (p[:, None] for p in model.rotary_emb(x, torch.arange(n+d)[None]))
    mask = F.pad(pattern, (n, 0), value=True)
    for layer in model.layers:
        a = layer.self_attn
        z = layer.input_layernorm(x)
        q = a.q_norm(a.q_proj(z).view(1, d, 4, 4)).transpose(1, 2)
        q = rotate(q, cos[:, :, -d:], sin[:, :, -d:])
        mem = torch.cat((memory, z), 1)
        k = a.k_norm(a.k_proj(mem).view(1, n+d, 2, 4)).transpose(1, 2)
        k = rotate(k, cos, sin).repeat_interleave(2, 1)
        v = a.v_proj(mem).view(1, n+d, 2, 4).transpose(1, 2).repeat_interleave(2, 1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + a.o_proj(y.transpose(1, 2).reshape(1, d, 16))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    return model.head(model.norm(x))


class CheckGraphs(unittest.TestCase):
    def test_unused_storage_is_invisible(self):
        for n in range(1, 17):
            for k, p in [("dspark", "graph-7"), ("dspark", "graph-11"), ("dspark", "graph-open"),
                         ("dflash-deepspec", "graph-15"), ("dflash-author", "graph-15"),
                         ("dspine", "graph-tree-unit")]:
                mask = pattern_for(k, p, "cpu")
                at = 23+n
                where, view = layout(torch.arange(80), torch.tensor([23]), torch.tensor([n]), 64, mask)
                self.assertEqual(len(where.unique()), len(where))
                self.assertEqual(where[:n].tolist(), list(range(23, at)))
                self.assertTrue((where[n:16] >= 64).all())
                self.assertTrue(view[:, :at].all())
                self.assertTrue(torch.equal(view[:, where[16:]], mask))
                self.assertFalse(view[:, at+len(mask):].any())
        with self.assertRaises(ValueError):
            pattern_for("dspark", "graph-17", "cpu")

    @torch.inference_mode()
    def test_variable_acceptance_matches_dynamic_attention(self):
        torch.manual_seed(21)
        model = Toy().eval()
        seq = torch.randint(0, 40, (1, 96))
        states = [torch.randn(1, 96, 16) for _ in range(4)]
        history = torch.cat((states[1], states[3]), dim=-1)
        for p in ["graph-7", "graph-11", "graph-15", "graph-open"]:
            draft = GraphDraft(model, "dflash-deepspec", p, None, capacity=96)
            for start, n in [(29, 0), (30, 1), (38, 8), (54, 16), (57, 3), (2, 0), (3, 1)]:
                if n == 0:
                    draft.begin(seq, NS(hidden_states=states), None, start)
                else:
                    out = NS(hidden_states=[t[:, start-n:start] for t in states])
                    draft.update(out, None, None, None, n, None)
                block, reused = draft.propose(seq, start)
                gold = independent(model, history[:, :start], seq[:, start], draft.pattern)
                torch.testing.assert_close(model.logits, gold, rtol=2e-5, atol=2e-6)
                self.assertTrue(torch.equal(block.ids, gold.argmax(-1)))
                self.assertFalse(reused)
            draft.slices.append(history[:, 3:6])
            with self.assertRaises(ValueError):
                draft.propose(seq, 7)
