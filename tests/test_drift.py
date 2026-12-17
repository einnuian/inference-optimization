import importlib.util
import unittest

import torch

from training.reuse.drift import describe, substitute_linear, trajectory
from training.reuse.static import StaticQwen
from training.reuse.trace_export import verify


class DriftTest(unittest.TestCase):
    def test_restore_even_on_error(self):
        net = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False))
        sample = torch.randn(3, 4)
        ref = net(sample)
        net[1].forward = net[1].forward
        with self.assertRaises(ArithmeticError):
            with substitute_linear(net, lambda v, layer: v+1) as n:
                self.assertEqual(n, 2)
                torch.testing.assert_close(net(sample), sample+2)
                raise ArithmeticError
        torch.testing.assert_close(net(sample), ref)
        self.assertNotIn("forward", vars(net[0]))
        self.assertIn("forward", vars(net[1]))

    def test_margins_and_ties(self):
        x = torch.ones(3, 4, 7)
        y = x.clone()
        y[1, 2:] += .1
        a = torch.tensor([[4., 2.], [3., 3.], [8., 9.]])
        b = torch.tensor([[4., 2.], [3., 4.], [9., 8.]])
        s = describe((a, x), (b, y))
        self.assertEqual((s["different"], s["identical_logits"], s["identical_states"]), (2, 1, 2))
        self.assertEqual([c["position"] for c in s["changes"]], [2, 3])
        self.assertEqual([c["first_layer"] for c in s["changes"]], [2, -1])
        self.assertEqual(s["changes"][0]["reference_loss"], 0.)
        verify(s, 3)
        for patch in [dict(identical_logits=3), dict(different=0),
                      dict(changes=[s["changes"][0]]*2), dict(steps=2)]:
            with self.assertRaises(ValueError):
                verify(dict(s, **patch), 3)
        with self.assertRaises(ValueError):
            describe((b, x), (b*float("inf"), x))

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "Cluster Transformers")
    @torch.inference_mode()
    def test_anchored_replay(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(123)
        c = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64)
        c._attn_implementation = "sdpa"
        net = Qwen3ForCausalLM(c).eval()
        fixed = StaticQwen(net, capacity=64, fixed=False)
        inp = torch.tensor([[4, 5, 3, 2]])
        answer, ref = trajectory(net, inp, 13, set())
        self.assertEqual(len(answer), 13)
        same = trajectory(net, inp, 13, set(), answer=answer,
                          product=lambda x, m: torch.nn.functional.linear(x, m.weight))[1]
        self.assertEqual(describe(ref, same)["identical_logits"], 12)
        wide = trajectory(fixed, inp, 13, set(), answer=answer, block=8)[1]
        for a, b in zip(ref, wide):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
