"""Verify that both interventions consume the same supplied tokens before decoding."""
import unittest

from training.reuse.cpu_quality import complete


class CpuQuality(unittest.TestCase):
    def test_prefill_granularity_and_eos(self):
        for fresh in (False, True):
            seen = []
            def step(tokens):
                seen.append(tokens)
                return tokens[-1]+1
            self.assertEqual(complete(step, [21, 13], [8, 4, 5], {18, 7}, 10, fresh), [8, 4, 5, 6, 7])
            self.assertEqual(seen, [[21, 13, 8, 4, 5], [6]] if fresh else [[21, 13], [8], [4], [5], [6]])

    def test_terminal_token_and_cap(self):
        self.assertEqual(complete(lambda _: 3, [2], [7], {8}, 2, True), [7, 3])
        self.assertEqual(complete(lambda _: 8, [2], [7], {8}, 4, False), [7, 8])
        for forced in ([], [8], [7, 7]):
            with self.assertRaises(ValueError):
                complete(lambda _: 3, [2], forced, {8}, 2, True)
