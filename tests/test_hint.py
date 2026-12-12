from types import SimpleNamespace
import unittest

import torch
from torch import nn

from training.reuse.decode import decode_head
from training.reuse.hint import adjust, candidates, predict


class Hints(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(14)
        emb = nn.Embedding.from_pretrained(torch.randn(32, 8, generator=g))
        output = nn.Linear(8, 32, bias=False)
        output.weight.data.copy_(torch.randn(32, 8, generator=g))
        self.head = SimpleNamespace(markov_head_type="vanilla", markov_w1=emb,
                                    markov_w2=output, compute_step_bias=lambda t, h: output(emb(t)))
        self.base = torch.randn(5, 15, 32, generator=g)
        self.prev = torch.randint(32, (5,), generator=g)
        self.full = decode_head(SimpleNamespace(markov_head=self.head), self.base, self.prev)

    def test_shift_is_exclusive_and_uses_actual_anchor(self):
        hint = self.base.argmax(-1)
        a = adjust(self.head, self.base, self.prev, hint)
        hint[:, 1:] = (hint[:, 1:]+1) % 32
        b = adjust(self.head, self.base, self.prev, hint)
        self.assertTrue(torch.equal(a[:, :2], b[:, :2]))
        self.assertTrue(torch.equal(a[:, 0].argmax(-1), self.full[:, 0]))
        self.assertFalse(torch.equal(a[:, 2:], b[:, 2:]))

    @torch.inference_mode()
    def test_restricted_transition_solves_original_scores(self):
        for mode in ["shift", "base", "union"]:
            grid = candidates(self.head, self.base, self.prev, 8, mode)
            prev = self.prev
            expected = []
            for i, ids in enumerate(grid.unbind(1)):
                bias = self.head.compute_step_bias(prev, None)
                keep = torch.zeros_like(bias, dtype=torch.bool).scatter_(1, ids, True)
                prev = (self.base[:, i]+bias).masked_fill(~keep, -torch.inf).argmax(-1)
                expected.append(prev)
            actual = predict(self.head, self.base, self.prev, 8, mode)
            self.assertTrue(torch.equal(torch.stack(expected, 1), actual))
            if mode in {"shift", "union"}:
                self.assertTrue(torch.equal(self.full[:, 0], actual[:, 0]))
        with self.assertRaises(ValueError):
            predict(self.head, self.base, self.prev, 5, "union")

    def test_dense_limit_and_fixed_point(self):
        self.assertTrue(torch.equal(self.full, predict(self.head, self.base, self.prev, 32, "shift")))
        seed = self.base.argmax(-1)
        for i in range(1, 16):
            seed = adjust(self.head, self.base, self.prev, seed).argmax(-1)
            self.assertTrue(torch.equal(seed[:, :i], self.full[:, :i]))
