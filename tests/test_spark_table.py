"""Compare each prefix with both registered paths on a shared score table."""
from unittest import TestCase
from unittest.mock import patch

import torch

from test_temperature import build
from training.reuse.spark_table import BOUNDS, DRAFTERS, candidates, replay, routes


class PrefixTests(TestCase):
    def test_strict_one_token_schedule(self):
        torch.manual_seed(7)
        target, draft = build()["dspark", DRAFTERS["dspark"]]
        prompt, answer = [2, 3, 1, 3, 1, 4], [5, 6, 7, 2, 4, 8, 2, 3, 3]
        def run(tokens):
            states = target(torch.tensor([prompt+tokens[:-1]])).hidden_states
            return replay(draft, prompt, tokens, dict(enumerate(states)))
        seen = []
        def inspect(grid, history):
            self.assertEqual(history, prompt+answer[:len(seen)+1])
            seen.append(history)
            return candidates(grid, history)
        with patch("training.reuse.spark_table.candidates", side_effect=inspect):
            table = run(answer)
        self.assertEqual(len(seen), len(answer)-1)
        result = routes(table, len(answer))
        self.assertTrue(all(sum(p) == len(answer)-1 for p in result.values()))
        self.assertEqual(set(result), set(BOUNDS))

    def test_paths_can_skip_rows_and_share_a_later_prefix(self):
        table = [dict.fromkeys(BOUNDS, 1) for _ in range(4)]
        table[0]["original"] = 3
        table[1]["half"] = 2
        visits = routes(table, 5)
        self.assertEqual(visits["original"], [3, 1])
        self.assertEqual(visits["half"], [1, 2, 1])
        self.assertEqual(routes([], 1)["original"], [])
        for change in (dict(table[-1], half=2), {}, dict(table[-1], chain=0)):
            with self.assertRaises(ValueError):
                routes(table[:-1]+[change], 5)
        with self.assertRaises(ValueError):
            routes(table, 7)
