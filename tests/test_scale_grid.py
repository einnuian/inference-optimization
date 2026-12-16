"""Test that score and length comparisons share the same history."""
import unittest

import torch

from test_temperature import Target, Toy, bridge
from training.reuse.scale_grid import (DRAFTS, PARTS, RULES, GraphTree, changes, choose,
                                       live_route, predictions)


class Scale(unittest.TestCase):
    def test_complete_crossing(self):
        rows = [(i, k) for k, n in (("mixed", 30), ("math", 24)) for i in range(n)]
        pieces = [choose(rows, j) for j in range(PARTS)]
        self.assertTrue(all(len(piece) == 9 for piece in pieces))
        self.assertCountEqual(rows, sum(pieces, []))
        for data in (rows[:-1], rows[::-1], rows[:-1]+rows[:1]):
            with self.assertRaises(ValueError):
                choose(data, 0)

    @torch.inference_mode()
    def test_live_and_recorded(self):
        torch.manual_seed(88)
        net = Target(Toy().eval())
        weights = net.model, bridge(net.model)
        prompt, answer = list(range(20)), list(range(31))
        out = net(torch.tensor([prompt+answer[:-1]]))
        hidden = dict(enumerate(out.hidden_states))
        tables = {}
        for d, key in DRAFTS.items():
            draft = GraphTree(weights, "dspine", key, net, capacity=160)
            t = predictions(draft, hidden, prompt, answer, d)
            self.assertEqual(t["scores"].shape, (30, d, 16, 16))
            for r in RULES:
                self.assertTrue(live_route(draft, hidden, prompt, answer, t, r)["same_route"])
            tables[d] = t
        self.assertEqual(changes(tables[15], tables[31])["starts"], 30)
        with self.assertRaises(ValueError):
            changes(tables[31], tables[15])

    def test_first_fifteen(self):
        t = dict(scores=torch.zeros(4, 31, 16, 16), candidates=torch.zeros(4, 31, 16))
        short = {k: v[:, :15].clone() for k, v in t.items()}
        t["scores"][:2, 0] += 1
        t["candidates"][1:3, 0] += 1
        t["candidates"][:, 15:] += 1
        self.assertEqual(changes(short, t),
                         dict(starts=4, shortlist=2, changed_scores_without_id_change=1))
