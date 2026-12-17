"""Check slot ownership, private refiner storage and host decisions after grouped drafting."""
from types import SimpleNamespace as NS
from unittest import TestCase, mock

import torch

from test_graphdraft import Toy
from test_paired_decode import Bank, Engine
from test_slot_decode import ShortTree, run
from training.reuse.draft_replay import Group, subsets
from training.reuse.fork import Packed
from training.reuse.graphdraft import GraphDraft
from training.reuse.slot_decode import SHORT, evidence, generate
from training.reuse.tree import Proposal


def select(refiner, scores, stash, ids):
    prev = torch.arange(15)[None]
    refiner.tree = Packed(torch.zeros_like(prev), prev+1, prev[:, None] <= prev[:, :, None], prev)
    return scores.argmax(-1)[None]


class ReplayTests(TestCase):
    def setUp(self):
        torch.manual_seed(349)
        model = Toy().eval().requires_grad_(False)
        target = NS(get_output_embeddings=lambda: model.head, get_input_embeddings=lambda: model.embed_tokens)
        bridge = NS(write_layer=lambda x, ids, i: (x, ids.clone()))
        self.drafts = [GraphDraft((model, bridge), "dspine", SHORT, target, 96) for _ in range(4)]

    @mock.patch.object(Proposal, "select", select)
    @torch.inference_mode()
    def test_all_fifteen_subsets_preserve_inputs_and_the_independent_tree(self):
        self.assertEqual(len(set(subsets())), 15)
        for shared in (True, False):
            group = Group(self.drafts, shared=shared, fixed=False)
            for key in subsets():
                active, refs = [], []
                for j in key:
                    d = self.drafts[j]
                    n = (1, 14, 22, 55)[j]
                    tokens = torch.randint(0, 40, (1, n+1))
                    y = NS(hidden_states=[torch.randn(1, n, 16) for _ in range(4)])
                    d.begin(tokens, y, None, n)
                    result, _ = d.propose(tokens, n)
                    refs.append((result.ids, d.refiner.tree))
                    d.begin(tokens, y, None, n)
                    cache = NS(get_seq_length=lambda n=n: n)
                    active.append(NS(cache=cache, buffer=tokens, owner=j, draft=d))
                out = group(active)
                for r, (ids, tree), (ref, original) in zip(active, out, refs, strict=True):
                    self.assertTrue(torch.equal(ids, ref))
                    self.assertIs(original, r.draft.refiner.tree)
                    self.assertIsNot(original, tree)
                    self.assertEqual(r.draft.cursor, r.cache.get_seq_length())
                    self.assertFalse(r.draft.slices)

    def test_inactive_owners_and_wrong_groups(self):
        group = Group(self.drafts, shared=True, fixed=False)
        with self.assertRaises(RuntimeError):
            group.capture()
        for key in ((), (0, 0), (2, 1), (4,), (-1,), (0,)):
            with self.assertRaises(ValueError):
                group([NS(owner=i, draft=self.drafts[1]) for i in key])
        with self.assertRaises(ValueError):
            Group(self.drafts[:2]*2, shared=False, fixed=False)

    def test_refill_updates_the_correct_request_through_the_group_hook(self):
        engine = Engine()
        engine.banks.extend([Bank(), Bank()])
        drafts = [ShortTree(31) for _ in range(4)]
        start = (30, 4, 23, 2, 13, 15, 21, 31)
        prompts = [torch.tensor([[i, x]]) for i, x in enumerate(start)]
        orders, active = [], []

        def group(requests):
            active.append(tuple(r.owner for r in requests))
            pending = []
            for r in requests:
                b, _ = r.draft.propose(r.buffer, r.cache.get_seq_length())
                pending.append((b.ids, r.draft.refiner.tree))
                r.draft.refiner.tree = None
            return pending

        rows, begins, calls = generate(engine, prompts, drafts, "tree4", 35, {32},
                                        audit=True, finished=orders.append, group=group)
        expected, details, widths, order = run("tree4", start)
        self.assertEqual([r[0] for r in rows], expected)
        self.assertEqual(evidence(rows, begins, calls, "tree4", 35, {32}), details)
        self.assertEqual((engine.widths, orders), (widths, order))
        self.assertEqual(calls, len(active))
        self.assertTrue(any(len(k) < 4 for k in active))
        with self.assertRaises(ValueError):
            generate(engine, prompts, drafts, "chain4", 35, {32}, group=group)
        with self.assertRaises(ValueError):
            generate(engine, prompts, drafts, "tree4", 35, {32}, group=lambda x: [])
