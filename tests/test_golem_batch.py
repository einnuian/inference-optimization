"""Check each owner subset, the packed GEMMs and the surviving requests after a departure."""
from copy import copy
from types import SimpleNamespace as NS
from unittest import TestCase

import torch

from test_packet_decode import Script, system
from test_temperature import Target, Toy, bridge
from training.reuse.draft_replay import subsets
from training.reuse.golem_batch import BatchedDraft, hidden
from training.reuse.graphdraft import GraphTree
from training.reuse.group_graph import same
from training.reuse.packet_decode import generate, measure
from training.reuse.packet_system import DEEP


def setup():
    torch.manual_seed(101)
    net = Target(Toy().eval().requires_grad_(False))
    parts = net.model, bridge(net.model)
    ds = [GraphTree(parts, "dspine", DEEP, net, 160) for _ in range(4)]
    return net, ds, BatchedDraft(ds, fixed=False)


class DraftTest(TestCase):
    @torch.inference_mode()
    def test_all_subsets_and_one_head_per_round(self):
        net, states, group = setup()
        refs = []
        for d, n in zip(states, (1, 31, 37, 128), strict=True):
            tokens = torch.randint(0, 40, (1, n+1))
            d.begin(tokens, net(tokens[:, :n]), None, n)
            result, _ = d.propose(tokens, n)
            refs.append((result.ids, d.refiner.tree))
        calls = []
        hook = net.model.head.register_forward_pre_hook(lambda _, x: calls.append(x[0].shape))
        for key in subsets():
            replies = group.replay(key)
            self.assertEqual(calls.pop(), (len(key), 31, 16))
            self.assertFalse(calls)
            for i, reply in zip(key, replies, strict=True):
                self.assertTrue(same(refs[i], reply))
        hook.remove()

    @torch.inference_mode()
    def test_partial_commits_full_commits_and_isolation(self):
        net, ds, batch = setup()
        tokens = torch.randint(0, 40, (4, 161))
        requests = []
        for i, d in enumerate(ds):
            n = 11+i*5
            cursor = NS(size=n)
            q = NS(owner=i, draft=d, buffer=tokens[i:i+1], cache=cursor)
            cursor.get_seq_length = lambda c=cursor: c.size
            d.begin(q.buffer, net(q.buffer[:, :n]), None, n)
            requests.append(q)
        batch(requests)
        prior = [(k.clone(), v.clone()) for k, v in ds[1].bank]
        live = [requests[i] for i in (0, 2, 3)]
        for q, count in zip(live, (1, 32, 7), strict=True):
            n = q.cache.size
            q.draft.collect(net(q.buffer[:, n:n+count]), count)
            q.cache.size += count
        results = batch(live)
        for q, result in zip(live, results, strict=True):
            d = q.draft
            self.assertEqual(d.cursor, q.cache.size)
            self.assertFalse(d.slices)
            self.assertTrue(same(result, (d.forward(), d.refiner.tree)))
        for layer, old in zip(ds[1].bank, prior, strict=True):
            for before, now in zip(old, layer, strict=True):
                self.assertTrue(torch.equal(before, now))
        x, _ = hidden(ds)
        ds[2].features.add_(12.)
        ds[2].noise[:, 0] = (ds[2].noise[:, 0]+1) % 40
        y, _ = hidden(ds)
        self.assertEqual([torch.equal(a, b) for a, b in zip(x, y, strict=True)], [True, True, False, True])

    def test_reject_aliasing_and_variant_policies(self):
        _, ds, group = setup()
        for states in (ds[:3], ds[:3]+[ds[0]], ds[:3]+[copy(ds[0])]):
            with self.assertRaises(ValueError):
                BatchedDraft(states, fixed=False)
        with self.assertRaises(ValueError):
            group([NS(owner=1, draft=ds[3])])
        ds[0].refiner.depth = 23
        with self.assertRaises(ValueError):
            BatchedDraft(ds, fixed=False)
        ds[0].refiner.depth = 31
        ds[1].bank = ds[2].bank
        with self.assertRaises(ValueError):
            BatchedDraft(ds, fixed=False)

    def test_packet_submission_uses_returned_tree_and_records_live_sizes(self):
        def draft(active):
            out = []
            for q in active:
                d = q.draft
                block, _ = d.propose(q.buffer, q.cache.get_seq_length())
                out.append((block.ids, d.refiner.tree))
                d.refiner.tree = None
            return out
        engine, x = system()
        states = [Script(31) for _ in x]
        observations = []
        results, calls = generate(engine, x, states, (32, True), 44, {32}, group=draft, audit=True,
                                  observe=lambda step, n: observations.append((step, n)))
        self.assertEqual(observations[:2], [("start", 4), ("prefill", 4)])
        self.assertEqual(len(observations), 2+4*calls)
        for i, label in enumerate(("proposal", "verifier", "readback", "commit")):
            self.assertEqual(observations[2+i::4], [(label, len(b)) for b in engine.widths])
        measured = measure(engine, x, states, (32, True), 44, {32}, group=draft, sync=lambda: None)
        self.assertEqual(measured["ids"], [a for a, _ in results])
        with self.assertRaises(ValueError):
            generate(engine, x, states, (32, False), 12, {32}, group=draft)
        with self.assertRaises(ValueError):
            generate(engine, x, states, (32, True), 12, {32}, group=lambda active: [])
