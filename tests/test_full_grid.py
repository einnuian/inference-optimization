"""Check causal input windows and replay schedules without an external model."""
from types import SimpleNamespace
from unittest.mock import patch
import sys
import unittest

import torch

from test_temperature import Target, Toy, bridge
from test_committed_grid import toy
from training.reuse.compact import Config
from training.reuse.committed_grid import labels
from training.reuse.full_grid import (D31, RULES, compact_grid, grid, live_route, proposals,
                                      spine_grid, teacher, truncate)
from training.reuse.graphdraft import GraphTree


class FullGrid(unittest.TestCase):
    def test_horizon_hides_later_labels(self):
        ids = torch.arange(16).expand(12, 7, 16)
        table = grid(ids, torch.zeros(12, 7, 16, 16), list(range(13)), 7)
        for n in range(2, 14):
            short = truncate(table, n)
            self.assertTrue(torch.equal(short["target"], labels(ids[:n-1], list(range(n)))))
        with self.assertRaises(ValueError):
            truncate(table, 14)
        with self.assertRaises(ValueError):
            grid(ids*0, table["scores"], list(range(13)), 7)

    @torch.inference_mode()
    def test_proposal_schedule_and_hidden_suffix(self):
        torch.manual_seed(4)
        net = Target(Toy().eval())
        draft = GraphTree((net.model, bridge(net.model)), "dspine", D31, net, capacity=160)
        prompt, answer = list(range(24)), list(range(19))
        output = net(torch.tensor([prompt+answer[:-1]]))
        hidden = dict(enumerate(output.hidden_states))
        data = spine_grid(draft, hidden, prompt, answer)
        for r in RULES:
            route = live_route(draft, hidden, prompt, answer, data, r)
            self.assertTrue(route["same_route"])
            self.assertEqual(route["differences"]["advances"], 0)
        run = proposals(draft, hidden, prompt, answer)
        with self.assertRaises(ValueError):
            run(1)
        run(0)
        with self.assertRaises(ValueError):
            run(0)
        for x in hidden.values():
            x[:, len(prompt)+3:] += 1.
        answer[4:] = [0]*(len(answer)-4)
        changed = spine_grid(draft, hidden, prompt, answer)
        self.assertTrue(torch.equal(data["scores"][:4], changed["scores"][:4]))
        self.assertFalse(torch.equal(data["scores"][4:], changed["scores"][4:]))

    def test_compact_sees_only_earlier_states(self):
        net = toy()
        prompt, answer = list(range(8)), list(range(7))
        x = {j+1: torch.randn(1, 14, 16) for j in net.model.c.taps}
        data = compact_grid(net, x, prompt, answer)
        for layer in x.values():
            layer[:, 10:] = 1.
        changed = compact_grid(net, x, prompt, answer)
        self.assertTrue(torch.equal(data["scores"][:3], changed["scores"][:3]))
        self.assertFalse(torch.equal(data["scores"][3:], changed["scores"][3:]))

    def test_teacher_forces_original_token_after_a_disagreement(self):
        history = []
        class Model:
            def __call__(self, input_ids, **kwargs):
                history.extend(input_ids[0].tolist())
                hidden = input_ids.unsqueeze(-1).float()
                logits = torch.zeros(1, 1, 8)
                logits[:, :, 2] = 2
                return SimpleNamespace(hidden_states=[hidden]*36, logits=logits)
        def make():
            return SimpleNamespace(get_seq_length=lambda: len(history))
        a = SimpleNamespace(model=SimpleNamespace(target_layer_ids=[0, 2]))
        b = SimpleNamespace(model=SimpleNamespace(c=Config()))
        with patch.dict(sys.modules, transformers=SimpleNamespace(DynamicCache=make)):
            h, info = teacher(Model(), a, b, [7, 1], [2, 5, 2])
        self.assertEqual(history, [7, 1, 2, 5])
        self.assertEqual(info["departures"], [1])
        self.assertEqual(h[1][0, :, 0].tolist(), history)
