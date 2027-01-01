"""Check the Golem control, physical vocabulary rows and global shortlist ties."""
from unittest import TestCase

import torch

from test_temperature import Target, Toy, bridge
from training.reuse.best import audit
from training.reuse.graphdraft import GraphTree
from training.reuse.group_graph import same
from training.reuse.packet_layout import CAPACITY
from training.reuse.packet_system import DEEP
from training.reuse.readout_graph import build_pack, make_drafts, project, shortlist
from training.reuse.vocabulary import top16


class TestReadoutGraph(TestCase):
    def setUp(self):
        torch.manual_seed(97)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        model = Toy()
        model.head = torch.nn.Linear(16, 33024, bias=False)
        self.net = Target(model.eval().requires_grad_(False))
        base = bridge(model)
        base.tg, base.tsv = torch.randn(33024, 3), torch.randn(33024, 6)
        self.parts = model, base
        self.weight = model.head.weight
        self.order = torch.randperm(len(self.weight))
        self.pack = build_pack(self.weight, self.order)

    @torch.inference_mode()
    def test_control_tree_packed_scores_and_owner_isolation(self):
        head = self.net.get_output_embeddings()
        saved = head.weight.clone()
        full, reduced = make_drafts(self.parts, self.net, self.pack)
        states = full + reduced
        self.assertEqual((len(full), len(reduced)), (4, 4))
        self.assertEqual(len({id(d.refiner) for d in states}), 8)
        buffers = [x.data_ptr() for d in states for x in (d.features, d.noise, *d.bank[0])]
        self.assertEqual(len(set(buffers)), len(buffers))
        self.assertTrue(all(d.graph is None and d.head is head for d in states))
        self.assertTrue(all(d.pack is self.pack for d in reduced))
        self.assertTrue(torch.equal(self.pack.ids, self.order[:32768]))
        self.assertTrue(torch.equal(self.pack.packed, saved[self.order[:32768]]))
        control = GraphTree(self.parts, "dspine", DEEP, self.net, CAPACITY)
        tokens = torch.randint(40, (1, 96))
        start = 37
        active = control, full[0], reduced[0]
        prefill = self.net(tokens[:, :start])
        for d in active:
            d.begin(tokens, prefill, None, start)
        calls = []
        hook = head.register_forward_pre_hook(lambda _, args: calls.append(args[0].shape))
        self.addCleanup(hook.remove)
        ordered, columns = self.pack.ids.sort()
        for advance in (0, 32, 1):
            if advance:
                chunk = self.net(tokens[:, start:start+advance])
                start += advance
                for d in active:
                    d.collect(chunk, advance)
            calls.clear()
            outputs = [(d.propose(tokens, start)[0].ids, d.refiner.tree) for d in active]
            self.assertEqual(calls, [(1, 31, 16), (1, 31, 16)])
            self.assertTrue(same(outputs[0], outputs[1]))
            expected = ordered[top16(reduced[0].last_scores[:, columns])]
            self.assertTrue(torch.equal(reduced[0].last_candidates, expected))
            self.assertTrue(torch.equal(control.refiner.last_grid[0][0], full[0].last_candidates))
            self.assertTrue(torch.equal(full[0].last_hidden, reduced[0].last_hidden))
            self.assertEqual(full[0].last_hidden.shape, (31, 16))
            self.assertEqual(full[0].last_scores.shape, (31, len(saved)))
            self.assertEqual(reduced[0].last_scores.shape, (31, 32768))
            torch.testing.assert_close(reduced[0].last_scores, full[0].last_scores[:, self.pack.ids])
            for d, (ids, tree) in zip(active[1:], outputs[1:], strict=True):
                cand, scores = d.refiner.last_grid
                self.assertEqual(cand.shape, (1, 31, 16))
                self.assertEqual(ids.shape, (1, 31))
                self.assertTrue(torch.equal(cand[0], d.last_candidates))
                expected = audit(tree, scores.log_softmax(-1))
                self.assertTrue(torch.equal(ids, expected.tokens(cand)))
        self.assertTrue(torch.equal(saved, self.net.get_output_embeddings().weight))

    def test_cutoff_ties_in_every_position(self):
        (full,), (reduced,) = make_drafts(self.parts, self.net, self.pack, owners=1)
        for d in (full, reduced):
            scores = project(d, torch.zeros(31, 16))
            ids = self.pack.ids if d.pack else torch.arange(len(self.weight))
            # Include between zero and fifteen strict winners outside the smallest IDs.
            ordered, columns = ids.sort()
            for i, row in enumerate(scores):
                row[columns.flip(0)[:i % 16]] = 1.
            expected = torch.stack([torch.cat((ordered[:16-i % 16], ordered[len(ids)-i % 16:]))
                                    for i in range(31)])
            self.assertTrue(torch.equal(shortlist(d, scores), expected))

    def test_invalid_orders_and_foreign_weights(self):
        for order in (self.order[:32767], self.order * 0, self.order + 1):
            with self.assertRaises(ValueError):
                build_pack(self.weight, order)
        with self.assertRaises(ValueError):
            make_drafts(self.parts, self.net, build_pack(self.weight.clone(), self.order))
