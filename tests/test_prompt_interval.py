from collections import Counter
from itertools import product
import unittest

from training.reuse.prompt_interval import distribution, interval, paired


class PromptInterval(unittest.TestCase):
    def test_all_multiplicities_match_literal_draws(self):
        times = [(7, 3), (4, 6), (8, 7), (4, 4)]
        pairs = Counter()
        for draw in product(times, repeat=4):
            a, b = map(sum, zip(*draw))
            pairs[100*(1-b/a)] += 1
        observed = Counter()
        for value, count in distribution(times):
            observed[value] += count
        self.assertEqual(pairs, observed)
        self.assertEqual(interval([(2, 1), (6, 3)])["low_pct"], 50.)
        self.assertEqual(interval([(2, 1), (6, 3)])["high_pct"], 50.)

    def test_same_device_outputs_and_repeats(self):
        batch = [dict(job="A", prompt=i, repeat=j, method=m, output_tokens=40, seconds=t,
                      serial_same="1")
                 for i in (1, 2) for j in (0, 1) for m, t in (("r", 4), ("c", 3))]
        result = paired(batch, "r", "c")
        self.assertEqual((result["prompts"], result["faster"], result["saved_pct"]), (2,2,25.))
        for key, value in [("job","B"), ("output_tokens",41), ("serial_same","0"), ("seconds",0)]:
            with self.assertRaises(ValueError):
                paired(batch[:-1]+[dict(batch[-1], **{key:value})], "r", "c")
        for rows in (batch[:-1], batch[:-2], batch+batch[:1]):
            with self.assertRaises(ValueError):
                paired(rows, "r", "c")
