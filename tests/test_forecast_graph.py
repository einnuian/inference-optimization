"""Run the two passes against an independent full graph at forced anchor locations."""
import unittest

import torch

from test_temperature import Target, Toy, bridge
from training.reuse.adaptive_depth import LONG
from training.reuse.best import audit
from training.reuse.forecast_graph import RequestVocabulary
from training.reuse.forecast_vocab import RULES, choose
from training.reuse.graphdraft import GraphTree
from training.reuse.vocabulary import top16


class TestRequestVocabulary(unittest.TestCase):
    @torch.inference_mode()
    def test_public_prefix_only_and_shared_history(self):
        torch.manual_seed(196)
        net = Target(Toy().eval().requires_grad_(False))
        parts = net.model, bridge(net.model)
        size, cap = 28, 186
        freq = torch.randperm(41)[:36]
        for rule in RULES:
            runner = RequestVocabulary(parts, net, cap, freq, size, rule,
                                       capture=False, reserve=6, context=5)
            control = GraphTree(parts, "dspine", LONG, net, cap)
            for start in (63, 7):
                seq = torch.randint(41, (1, cap))
                for model in (runner, control):
                    model.begin(seq, net(seq[:, :start]), None, start)
                for i, advance in enumerate((0, 24, 1, 23, 15)):
                    if advance:
                        for model in (runner, control):
                            model.collect(net(seq[:, start:start+advance]), advance)
                        start += advance
                    ids, _ = runner.propose(seq, start)
                    ref, _ = control.propose(seq, start)
                    active = runner.first if i == 0 and rule != "fixed" else runner.reduced
                    self.assertEqual(runner.cursor, start)
                    self.assertEqual(runner.rounds, i+1)
                    self.assertEqual(runner.full_calls, int(rule != "fixed"))
                    self.assertIs(active.bank, runner.reduced.bank)
                    for a, b in zip(active.bank, control.bank, strict=True):
                        for left, right in zip(a, b, strict=True):
                            self.assertTrue(torch.equal(left[:, :, :start], right[:, :, :start]))
                    scores = net.model.head(active.last_hidden)
                    if i == 0:
                        chosen = choose(freq, seq[0, :start+1], scores, sizes=(size,), reserve=6, context=5)
                        kept = chosen[rule, size]
                    self.assertTrue(torch.equal(runner.pack.ids.sort().values, kept))
                    cand, logits = runner.refiner.last_grid
                    if active is runner.first:
                        self.assertTrue(torch.equal(ref.ids, ids.ids))
                    else:
                        # Independently order scores projected through the packed head.
                        order = runner.pack.ids.argsort()
                        expected = kept[top16(active.last_scores[:, order])]
                        self.assertTrue(torch.equal(cand[0], expected))
                        torch.testing.assert_close(active.last_scores[:, order], scores[:, kept])
                    result = audit(runner.refiner.tree, logits.log_softmax(-1))
                    self.assertTrue(torch.equal(ids.ids, result.tokens(cand)))
                with self.assertRaises(ValueError):
                    runner.propose(seq, start)

    @torch.inference_mode()
    def test_reject_unconfirmed_gap_and_uninitialized_list(self):
        net = Target(Toy().eval().requires_grad_(False))
        runner = RequestVocabulary((net.model, bridge(net.model)), net, 116, torch.arange(41),
                                   24, "combined", capture=False, reserve=5, context=4)
        seq = torch.randint(41, (1, 80))
        runner.begin(seq, net(seq[:, :26]), None, 26)
        with self.assertRaises(ValueError):
            runner.propose(seq[:, :26], 26)
        runner.propose(seq, 26)
        runner.collect(net(seq[:, 26:28]), 2)
        runner.pack.reset()
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            runner.propose(seq, 28)
