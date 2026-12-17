"""Compare dense and cached score histories over short windows, wraps and resets."""
from unittest import TestCase

import torch

from test_compact import TOY, Frozen
from training.reuse.compact import Compact
from training.reuse.folded import Folded
from training.reuse.score_memory import ScoreMemory
from training.reuse.score_readout import CachedScores


class TestScoreReadout(TestCase):
    def setUp(self):
        torch.manual_seed(507)
        self.m = ScoreMemory("scores", TOY).eval().double().requires_grad_(False)
        self.m.gate.weight.normal_()
        self.m.final.weight.uniform_(-.5, 1.3)
        self.head = Frozen().eval().double().head

    def compare(self, dtype):
        m, head = self.m.to(dtype), self.head.to(dtype)
        states = [torch.randn(23, TOY.target, dtype=dtype) for _ in range(len(TOY.taps)+1)]
        states[-1][4].zero_()
        embedding = torch.randn(1, TOY.target, dtype=dtype)
        cache = CachedScores(m, head, chunk=5)
        addresses = [t.data_ptr() for t in (cache.order, cache.inv, cache.scores)]
        for start in (1, 4, 3, 2):
            cache.start(states[-1][:start])
            end = start
            for n in (0, 1, 4, 2, 3, 3, 1):
                if n:
                    value = states[-1][end:end+n]
                    score = head(value)
                    cache.append(value, score)
                    score.fill_(float("nan"))
                end += n
                assert addresses == [t.data_ptr() for t in (cache.order, cache.inv, cache.scores)]
                features = [s[max(end-TOY.window, 0):end] for s in states]
                memory = m.memory(features)
                length = torch.tensor([len(memory)])
                dense = head(m(memory, length, embedding))
                actual = cache.inputs(memory, length, embedding)
                self.assertEqual(actual.dtype, dtype)
                tolerance = 2e-12 if dtype == torch.float64 else .05
                torch.testing.assert_close(actual, dense, rtol=tolerance, atol=tolerance)
        self.assertEqual(cache.nbytes, TOY.vocab*TOY.width*head.weight.element_size())
        self.assertGreater(cache.cache_bytes, TOY.vocab*TOY.window*head.weight.element_size())

    def test_all_window_lengths_and_wrap(self):
        self.compare(torch.float64)

    def test_reduced_precision(self):
        self.compare(torch.bfloat16)

    def test_wrong_arm_and_wrong_capture_shapes(self):
        for m in (Compact(TOY), ScoreMemory("separate", TOY), ScoreMemory("original", TOY)):
            with self.assertRaises(ValueError):
                CachedScores(m.double().eval().requires_grad_(False), self.head)
        with self.assertRaises(ValueError):
            Folded(self.m, self.head)
        r = CachedScores(self.m, self.head)
        h = torch.randn(5, TOY.target, dtype=torch.float64)
        s = self.head(h)
        for n, k in ((0, 0), (5, 5), (3, 2)):
            with self.assertRaises(ValueError):
                r.append(h[:n], s[:k])
        with self.assertRaises(ValueError):
            r.append(h[:1], s[:1].float())
        with self.assertRaises(ValueError):
            r.start(h)
