"""Hold supplied IDs and final query length fixed when comparing cache states."""
from types import SimpleNamespace
import unittest

import torch

from training.reuse.schedule_state import SCHEDULES, Boundary, continue_from, distance, inspect


class ScheduleState(unittest.TestCase):
    def test_three_histories_share_the_same_prefix_and_stop(self):
        observed = []
        for schedule in SCHEDULES:
            blocks = []
            def step(x):
                blocks.append(x)
                return x[-1]+1
            answer = continue_from(step, [1, 2], [3, 5, 8], {11}, 9, schedule)
            self.assertEqual(answer, [3, 5, 8, 9, 10, 11])
            self.assertEqual(sum(blocks, []), [1, 2]+answer[:-1])
            observed.append(blocks[:-2])
            self.assertEqual(continue_from(step, [1], [4], {12}, 2, schedule), [4, 5])
            with self.assertRaises(ValueError):
                continue_from(step, [1], [2, 4], {2}, 9, schedule)
        self.assertEqual(observed, [[[1, 2], [3], [5], [8]], [[1, 2, 3, 5, 8]], [[1, 2, 3, 5], [8]]])

    def test_copy_cache_and_distinguish_old_from_last(self):
        layers = [SimpleNamespace(keys=torch.zeros(1, 2, 5, 3), values=torch.zeros(1, 2, 5, 3))
                  for _ in range(4)]
        cache = SimpleNamespace(layers=layers, get_seq_length=lambda: 5)
        a = Boundary.capture(cache, 5, 1)
        layers[3].keys[0, 1, 3, 1] = 1.
        layers[1].values[0, 0, 4, :] = .5
        b = Boundary.capture(cache, 5, 1)
        c = Boundary.capture(cache, 5, 5)
        result = inspect({"incremental": a, "split": b, "together": c}, 5)
        delta = result["incremental/split"]
        self.assertEqual(delta["query_width"], [1, 1])
        self.assertEqual(delta["keys"]["prior"]["first"], [3, 3])
        self.assertEqual(delta["keys"]["last"]["maximum"], 0.)
        self.assertEqual(delta["values"]["last"]["layer_positions"], 1)
        self.assertEqual(result["split/together"]["keys"]["prior"]["maximum"], 0.)
        with self.assertRaises(ValueError):
            inspect({"incremental": a, "split": c, "together": c}, 5)
        with self.assertRaises(ValueError):
            Boundary.capture(cache, 4, 1)
        with self.assertRaises(ValueError):
            distance(a.keys, b.keys.double())
        layers[2].values[0, 1, 3, 1] = float("inf")
        with self.assertRaises(ValueError):
            Boundary.capture(cache, 5, 1)
