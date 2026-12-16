"""Exercise causal, state and output checks for the Compact prefix replay."""
import unittest

import torch
from torch import nn

from training.reuse.committed_grid import FrozenReadout, labels, one_prefix, proposal, table
from training.reuse.compact_graph import CapturedCompact
from training.reuse.mtp_tree import MarkovTree
from training.reuse.compact import Compact, CompactDraft, Config
from training.reuse.leaf_value import measure, table_moves


def toy():
    torch.manual_seed(812)
    config = Config(target=16, vocab=40, width=16, ffn=24, heads=2, window=4, rank=4)
    teacher = FrozenReadout.__new__(FrozenReadout)
    teacher.embed = nn.Embedding(40, 16)
    teacher.head = nn.Linear(16, 40, bias=False)
    return CompactDraft(Compact(config).eval(), teacher, "fresh")


class CommittedGrid(unittest.TestCase):
    def test_every_anchor_matches_the_independent_prefix(self):
        net = toy()
        for base in (1, 4):
            answer = [1, 4, 20, 13, 8, 2, 19, 11, 15, 21]
            states = torch.randn(4, base+len(answer)-1, 16)
            data, checks = table(net, base, states, answer, batch=4)
            self.assertEqual(checks["anchors"], len(answer)-1)
            self.assertEqual(checks["single_probes"], len(answer)-1)
            for i in range(len(answer)-1):
                start = base+i
                left = max(0, start-4)
                expected = proposal(net, states[:3, left:start], torch.tensor([start-left]), torch.tensor([answer[i]]))
                self.assertTrue(torch.equal(data["candidates"][i], expected.candidates[0]))
                torch.testing.assert_close(data["scores"][i], expected.scores[0], rtol=1e-4, atol=1e-5)
            self.assertEqual(measure(table_moves(data, (8,))[8])["starts"], len(answer)-1)

    def test_single_prefix_uses_the_serving_runner_input_layout(self):
        net = toy()
        target = FrozenReadout.__new__(FrozenReadout)
        target.embed, target.head = net.embed, net.head
        runner = CapturedCompact(net.model, target, "graph-7")
        runner.refiner = MarkovTree("best", 31)
        token = torch.tensor([5])
        for count in (8, 2, 4, 1):
            x = torch.randn(3, count, 16)
            runner.anchor.copy_(token)
            length = min(count, 4)
            runner.length.fill_(length)
            for old, new in zip(runner.views, x, strict=True):
                old[:length].copy_(new[-length:])
            runner.forward()
            expected = runner.refiner.grid
            grid = one_prefix(net, x, token)
            self.assertTrue(torch.equal(grid.candidates, expected.candidates))
            self.assertTrue(torch.equal(grid.scores, expected.scores))

    def test_future_features_and_labels_never_enter_the_proposal(self):
        net = toy()
        answer = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        x = torch.randn(4, 13, 16)
        a, _ = table(net, 4, x, answer)
        for pivot in (0, 3, 6):
            affected = x.clone()
            affected[:3, 4+pivot:] = torch.randn_like(affected[:3, 4+pivot:])*100
            affected[-1] = torch.randn_like(affected[-1])
            alt = [v if j <= pivot else 11+v for j, v in enumerate(answer)]
            b, _ = table(net, 4, affected, alt)
            for key in ("candidates", "scores"):
                self.assertTrue(torch.equal(a[key][:pivot+1], b[key][:pivot+1]))

    def test_aligned_labels_and_terminal_answer(self):
        choices = torch.arange(16).expand(4, 7, 16)
        answer = [29, 2, 19, 8, 12]
        out = labels(choices, answer)
        self.assertEqual(out[0].tolist(), [2, -1, 8, 12, -1, -1, -1])
        self.assertEqual(out[3].tolist(), [12, -1, -1, -1, -1, -1, -1])
        with self.assertRaises(ValueError):
            labels(choices, answer[1:])
        net = toy()
        self.assertEqual(table(net, 2, torch.randn(4, 2, 16), [1])[0], {})
        self.assertEqual(measure([])["checks"], 0)
        with self.assertRaises(ValueError):
            table(net, 3, torch.randn(4, 2, 16), [1])
        with self.assertRaises(ValueError):
            proposal(net, torch.randn(3, 2, 16), torch.tensor([3]), torch.tensor([1]))

    def test_teacher_projection_uses_the_state_after_the_anchor(self):
        net = toy()
        x = torch.randn(4, 13, 16)
        answer = [3]+net.head(x[-1, 4:]).argmax(-1).tolist()
        _, checks = table(net, 4, x, answer, batch=2)
        self.assertEqual(checks["teacher_batch_changes"], 0)
        answer[1] = (answer[1]+1)%40
        _, changed = table(net, 4, x, answer, batch=2)
        self.assertEqual(changed["teacher_single_changes"], 1)
