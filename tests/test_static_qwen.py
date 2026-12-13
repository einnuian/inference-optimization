"""Compare one-row decoding, full blocks, grouped attention and cache rollback."""
from types import SimpleNamespace as NS
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from training.reuse.static import Cursor, StaticQwen, attention, rotate


class Layer(nn.Module):
    def __init__(self, dim, heads, size):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(dim, eps=1e-6)
        self.post_attention_layernorm = nn.RMSNorm(dim, eps=1e-6)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(dim, heads*size, False)
        self.self_attn.k_proj = nn.Linear(dim, 2*size, False)
        self.self_attn.v_proj = nn.Linear(dim, 2*size, False)
        self.self_attn.o_proj = nn.Linear(heads*size, dim, False)
        self.self_attn.q_norm = nn.RMSNorm(size, eps=1e-6)
        self.self_attn.k_norm = nn.RMSNorm(size, eps=1e-6)
        self.mlp = nn.Module()
        self.mlp.act_fn = F.silu
        self.mlp.gate_proj = nn.Linear(dim, 32, False)
        self.mlp.up_proj = nn.Linear(dim, 32, False)
        self.mlp.down_proj = nn.Linear(32, dim, False)


class TinyQwen(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = NS(model_type="qwen3", attention_bias=False, hidden_act="silu",
                         num_hidden_layers=2, layer_types=["full_attention"]*2,
                         head_dim=4, num_attention_heads=4, num_key_value_heads=2)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([Layer(16, 4, 4) for _ in range(2)])
        self.model.embed_tokens = nn.Embedding(40, 16)
        self.model.norm = nn.RMSNorm(16, eps=1e-6)
        self.model.rotary_emb = self.rotary
        self.head = nn.Linear(16, 40, False)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.head

    def rotary(self, weight, positions):
        phase = positions.float()[..., None] * torch.tensor([1., .01, 1., .01])
        return phase.cos(), phase.sin()


class TestStatic(unittest.TestCase):
    @torch.inference_mode()
    def test_grouped_attention(self):
        torch.manual_seed(14)
        for n in [1, 2, 5, 8]:
            q = torch.randn(1, 8, n, 16)
            k, v = [torch.randn(1, 2, 17, 16) for _ in range(2)]
            mask = torch.arange(17)[None] <= (torch.arange(n)+3)[:, None]
            answer = attention(q, k, v, mask)
            ref = F.scaled_dot_product_attention(
                q, k.repeat_interleave(4, 1), v.repeat_interleave(4, 1), attn_mask=mask)
            torch.testing.assert_close(answer, ref.transpose(1, 2))

    @torch.inference_mode()
    def test_roll_back(self):
        torch.manual_seed(8)
        model = StaticQwen(TinyQwen().eval(), capacity=24, fixed=False)
        ids = torch.tensor([[2, 3, 9, 1, 6, 8, 5, 4, 2, 21, 21, 10, 1, 15, 9]])
        expected = model.step(ids, torch.arange(ids.size(1))).logits.clone()
        cursor = Cursor()
        model.step(ids[:, :4], torch.arange(4))
        cursor.size = 4
        for width, keep in [(7, 1), (8, 2), (5, 3), (2, 1), (4, 4)]:
            n = cursor.size
            inputs = ids[:, n:n+width].clone()
            inputs[:, keep:] = 19  # Discarded suffix can change on every tentative call.
            result = model(inputs, torch.arange(n, n+width)[None], cursor, True, True)
            torch.testing.assert_close(result.logits[:, :keep], expected[:, n:n+keep])
            self.assertEqual(cursor.size, n+width)
            cursor.crop(n+keep)
        self.assertEqual(cursor.size, 15)
        with self.assertRaises(ValueError):
            cursor.crop(16)

    def test_rotation(self):
        z = torch.tensor([[[[1., 2., 3., 4.]]]])
        out = rotate(z, torch.zeros_like(z), torch.ones_like(z))
        self.assertEqual(out.flatten().tolist(), [-3., -4., 1., 2.])


@unittest.skipUnless(__import__("importlib").util.find_spec("transformers"), "Cluster Transformers")
class TestHF(unittest.TestCase):
    @torch.inference_mode()
    def test_pinned_runtime(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM, DynamicCache
        torch.manual_seed(11)
        config = Qwen3Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64)
        config._attn_implementation = "sdpa"
        net = Qwen3ForCausalLM(config).eval()
        model = StaticQwen(net, capacity=64, fixed=False)
        cursor, reference = Cursor(), DynamicCache()
        ids = torch.randint(0, 64, (1, 24))
        pos = torch.arange(24)[None]
        for start, width, keep in [(0, 8, 8), (8, 8, 3), (11, 1, 1), (12, 6, 4), (16, 8, 8)]:
            x = ids[:, start:start+width].clone()
            x[:, keep:] = 1
            args = dict(input_ids=x, position_ids=pos[:, start:start+width],
                        output_hidden_states=True, use_cache=True)
            if not start:
                args["logits_to_keep"] = 1
            a = model(past_key_values=cursor, **args)
            b = net(past_key_values=reference, **args)
            torch.testing.assert_close(a.logits, b.logits, atol=1e-5, rtol=1e-5)
            for x, y in zip(a.hidden_states, b.hidden_states, strict=True):
                torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-5)
            cursor.crop(start+keep)
            reference.crop(start+keep)


class TestRoutes(unittest.TestCase):
    @torch.inference_mode()
    def test_siblings_and_compaction(self):
        for width in (8, 16, 32, 48, 64):
            self.check_tree(width)

    def check_tree(self, width):
        from training.reuse.tree import TreeQwen
        from training.reuse.fork import pack
        torch.manual_seed(1)
        net = TinyQwen().eval()
        routed = TreeQwen(net, capacity=width+4, fixed=False)
        reference = StaticQwen(net, capacity=width+4, fixed=False)
        cur = Cursor()
        prompt = torch.tensor([[4, 7, 2, 5]])
        routed.step(prompt, torch.arange(4))
        cur.size = 4
        scores = torch.randn(1, 8 if width > 32 else 6, 4, 4)
        tree = pack(scores, width-1, alternatives=2)
        ids = torch.randint(0, 40, (1, width))
        y = routed.verify_tree(ids, tree, cur)
        paths = [[0]]
        for i, parent in enumerate(tree.parent[0].tolist(), 1):
            paths.append(paths[parent]+[i])
        self.assertTrue(any(p != list(range(len(p))) for p in paths))
        for i, path in enumerate(paths):
            tokens = torch.cat([prompt, ids[:, path]], 1)
            gold = reference.step(tokens, torch.arange(tokens.size(1)))
            torch.testing.assert_close(y.logits[:, i], gold.logits[:, -1], rtol=2e-5, atol=1e-5)
            self.assertEqual(len(y.hidden_states), len(gold.hidden_states))
            for a, b in zip(y.hidden_states, gold.hidden_states):
                torch.testing.assert_close(a[:, i], b[:, -1], rtol=2e-5, atol=1e-5)
        pick = max((p for p in paths if p != list(range(len(p)))), key=len)
        routed.commit(cur, torch.tensor(pick))
        self.assertEqual(cur.size, len(pick)+4)
        new = torch.tensor([[6, 3, 14]])
        tokens = torch.cat([prompt, ids[:, pick], new], 1)
        gold = reference.step(tokens, torch.arange(tokens.size(1)))
        pred = routed.step(new, torch.arange(cur.size, cur.size+3))
        torch.testing.assert_close(pred.logits, gold.logits[:, -3:], rtol=2e-5, atol=1e-5)

    def test_wide_graphs_have_separate_buffers_and_respect_the_bank_end(self):
        from training.reuse.tree import TreeQwen
        from training.reuse.order_check import sample_paths
        model = TreeQwen(TinyQwen().eval(), capacity=70, fixed=False)
        for width in (7, 15, 31, 47, 63):
            self.assertIsNone(model.routed_graph(width))
            model.routed_graphs[width] = object()
        self.assertEqual(len({model.routed_graph(n) for n in model.routed_graphs}), 5)
        cache = Cursor()
        for start, n in ((7, 64), (1, 65)):
            cache.size = start
            allowed, position, _ = sample_paths(start, n, "cpu")
            tree = NS(depth=(position[1:]-start)[None], visible=allowed[None, 1:, 1:])
            with self.assertRaisesRegex(ValueError, "geometry"):
                model.verify_tree(torch.zeros(1, n, dtype=torch.long), tree, cache)

    def test_follow_and_replay(self):
        from training.reuse.tree import follow, audit_tree
        guesses = [5, 3, 4, 1, 8]
        parent = [0, 0, 1, 2, 1]
        top = [3, 4, 1, 6, 9, 7]
        for room, eos, rows, hits, tokens in [
                (8, set(), [0, 2, 4], 2, [3, 1, 9]), (8, {1}, [0, 2], 2, [3, 1]),
                (1, set(), [0], 1, [3]), (7, {3}, [0], 1, [3])]:
            self.assertEqual(follow(guesses, parent, top, eos, room), (rows, hits, tokens))
            audit_tree([[5, hits, len(rows), 0, guesses, top, parent]], [2]+tokens,
                       eos, min(room+1, len(rows)+1))
        with self.assertRaises(ValueError):
            follow([1, 1], [0, 0], [1, 2, 3], set(), 3)
        with self.assertRaises(ValueError):
            follow([3, 2], [1, 0], [2, 2, 2], set(), 3)
