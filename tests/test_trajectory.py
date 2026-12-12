import random
import unittest
from types import SimpleNamespace as NS

import torch

from training.reuse.decode import decode_head
from training.reuse.trajectory import after_rejection, paths, progress, solve


class Head:
    markov_head_type = "vanilla"

    def compute_step_bias(self, tok, hidden):
        return torch.nn.functional.one_hot((tok*3+1) % 11, 11).float()


class TestTrajectory(unittest.TestCase):
    def test_paths(self):
        for causal in (True, False):
            pos, mask = paths(torch.tensor([3, 5, 2]), 7, 3, causal)
            self.assertEqual(pos.tolist(), [[3, 4, 5, 5, 6, 7, 2, 3, 4]])
            for i in range(9):
                left = [3, 5, 2][i//3]
                a = 7+3*(i//3)
                b = 7+i+1 if causal else a+3
                self.assertEqual(torch.where(mask[0, 0, i])[0].tolist(),
                                 list(range(left))+list(range(a, b)))

    def test_progress(self):
        self.assertEqual(progress([1, 3], [1, 2, 4]), 2)
        self.assertEqual(progress([1, 2], [1, 2, 4]), 3)
        self.assertEqual(progress([1, 2], [1]), 1)
        self.assertEqual(progress([1, 2], [2]), 1)

    def test_vector_repair(self):
        m = NS(markov_head=Head())
        base = torch.randn(12, 7, 11)
        prev = torch.arange(12) % 11
        d = torch.arange(12) % 6+1
        repaired = after_rejection(m, base, prev, d)
        for i in range(len(base)):
            expected = decode_head(m, base[i:i+1, d[i]:], prev[i:i+1])[0]
            torch.testing.assert_close(repaired[i, d[i]:], expected)

    def test_dp_vs_enumeration(self):
        rng = random.Random(47)
        for _ in range(80):
            count = rng.randrange(3, 14)
            events = []
            for i in range(count):
                d = rng.randint(1, min(8, count-i))
                e = {"fresh": d}
                if d < 7 and i+d < count:
                    e["left"] = 7-d
                    e["support"] = 1
                    e["rejoin"] = False
                    for k in ("copy", "repair", "votes"):
                        e[k] = rng.randint(1, min(8-d, count-i-d))
                events.append(e)
            def brute(i):
                if i == count:
                    return [0.]
                edge = events[i]
                j = i+edge["fresh"]
                values = [1+x for x in brute(j)]
                if "left" in edge:
                    for k in ("repair", "copy", "votes"):
                        values.extend(1.75+x for x in brute(j+edge[k]))
                return values
            opt = solve(events, .25, "oracle-mix")
            self.assertAlmostEqual(opt["units"], min(brute(0)))
            self.assertEqual(solve(events, .25, "fresh"), solve(events, .25, "supported"))
            for k in ("fresh", "repair", "copy", "votes", "oracle-copy", "oracle-repair"):
                self.assertLessEqual(opt["units"], solve(events, .25, k)["units"])
