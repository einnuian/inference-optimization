"""Require independent draft histories, ranking and anchor removal for grouped heads."""
from types import SimpleNamespace as NS
from unittest import TestCase

import torch
from torch import nn

from test_graphdraft import Toy
from training.reuse.draft_group import paired, project
from training.reuse.graphdraft import GraphDraft
from training.reuse.slot_decode import SHORT


class GroupTests(TestCase):
    def setUp(self):
        torch.manual_seed(902)
        self.head = nn.Linear(16, 103, bias=False).double().requires_grad_(False).eval()
        self.states = [torch.randn(1, 16, 16, dtype=torch.float64) for _ in range(4)]

    def test_single_projection_per_group_with_zero_cross_talk(self):
        for states in (self.states[:1], self.states[:2], self.states[:3], self.states):
            for h in states:
                h[:, 0].fill_(float("nan"))
            calls = []
            hook = self.head.register_forward_pre_hook(lambda _, x: calls.append(x[0].shape[0]))
            merged = project(states, self.head, shared=True, fixed=False)
            self.assertEqual(calls, [15*len(states)])
            calls.clear()
            separate = project(states, self.head, shared=False, fixed=False)
            self.assertEqual(calls, [15]*len(states))
            hook.remove()
            for x, y in zip(merged, separate, strict=True):
                torch.testing.assert_close(x, y, atol=1e-12, rtol=1e-12)
        self.states[1][:, 1:].add_(10)
        changed = project(self.states, self.head, shared=True, fixed=False)
        self.assertEqual([torch.equal(a, b) for a, b in zip(merged, changed)],
                         [True, False, True, True])

    def test_rank_each_request_after_its_own_anchor_and_cache(self):
        model = Toy().eval().requires_grad_(False)
        target = NS(get_output_embeddings=lambda: model.head, get_input_embeddings=lambda: model.embed_tokens)
        bridge = NS(write_layer=lambda x, ids, i: (x, ids.clone()))
        drafts = [GraphDraft((model, bridge), "dspine", SHORT, target, 96) for _ in range(4)]
        independent = []
        for j, d in enumerate(drafts):
            def select(scores, stash, noise):
                self.assertTrue(torch.equal(stash, noise))
                return scores.argmax(-1)[None]
            d.refiner.select = select
            n = (5, 17, 27, 31)[j]
            tokens = torch.randint(0, 40, (1, n+1))
            output = NS(hidden_states=[torch.randn(1, n, 16) for _ in range(4)])
            d.begin(tokens, output, None, n)
            d.stage(tokens, n)
            independent.append(d.forward())
        for share in (False, True):
            result = paired(drafts, shared=share, fixed=False)
            for x, y in zip(independent, result, strict=True):
                self.assertTrue(torch.equal(x, y))
        with self.assertRaises(ValueError):
            paired(drafts[:2]*2, shared=True, fixed=False)
        drafts[0].head = self.head
        with self.assertRaises(ValueError):
            paired(drafts, shared=True, fixed=False)

    def test_incompatible_requests(self):
        for wrong in ([], self.states*2, [self.states[0][:, 1:]], [self.states[0].float()]):
            with self.assertRaises(ValueError):
                project(wrong, self.head, shared=True, fixed=False)
        with self.assertRaises(ValueError):
            project(self.states, self.head.train(), shared=True, fixed=False)
