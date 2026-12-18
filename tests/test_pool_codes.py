"""Exhaustively check the code averages and the final branch scores."""
from copy import deepcopy
from itertools import product
from unittest import TestCase

import torch

from test_committed_grid import toy
from training.reuse.committed_grid import table
from training.reuse.mtp_tree import Grid, propose
from training.reuse.pool_codes import POLICIES, RULES, estimate, predict_codes, seed, variants
from training.reuse.pool_replay import study
from training.reuse.pool_run import statistics


class CodeTest(TestCase):
    def test_expectation_from_all_paths(self):
        torch.manual_seed(49)
        for d in (1, 2, 4):
            codes = torch.randn(2, d, 3, 5)
            codes[:, 0] = codes[:, 0, :1].clone()
            x = torch.randn(2, d, 3, 3)
            grid = Grid(torch.arange(3).expand(2, d, 3), x)
            unary = torch.randn(2, d, 3)
            for rule in RULES:
                want = torch.zeros(2, d, 5)
                matrix = (unary[:, :, None].expand_as(x) if rule.startswith("independent") else x)
                p = matrix.softmax(-1)
                if rule in ("path", "independent_top"):
                    p = torch.zeros_like(p).scatter_(-1, matrix.argmax(-1, keepdim=True), 1.)
                for values in product(range(3), repeat=d):
                    parent = 0
                    prob = torch.ones(2)
                    for j, child in enumerate(values):
                        prob *= p[:, j, parent, child]
                        parent = child
                    for j, previous in enumerate((0, *values[:-1])):
                        want[:, j] += prob[:, None] * codes[:, j, previous]
                got = predict_codes(grid, codes, unary, rule)
                torch.testing.assert_close(got, want, rtol=1e-5, atol=3e-6)

    def test_dense_identity_and_branch_logits(self):
        draft = toy()
        for dtype in (torch.float32, torch.bfloat16):
            draft.model.to(dtype)
            draft.embed.to(dtype)
            head = draft.markov_head
            anchor = torch.tensor([3, 5])
            base = torch.randn(2, 7, 40, dtype=dtype)
            grid, codes, weight, unary = seed(head, base, anchor)
            mean = predict_codes(grid, codes, unary, "distribution")
            for j in range(1, 7):
                p = torch.ones(2, 1, 16)/16
                # The initial position has one parent repeated across the row.
                for t in range(j):
                    p = p @ grid.scores[:, t].softmax(-1)
                expected = (p.squeeze(1)[:, :, None] * (codes[:, j].float() @ weight.float().T)).sum(1)
                tol = .004 if dtype == torch.bfloat16 else .000002
                torch.testing.assert_close(mean[:, j].float() @ weight.float().T, expected, rtol=tol, atol=tol)
            for rule in RULES:
                g = estimate(head, base, anchor, rule)
                if rule == "independent_top":
                    ref = propose(head, base, anchor, "parallel")
                    self.assertTrue(torch.equal(g.candidates, ref.candidates))
                for j in range(7):
                    parent = g.candidates[:, j-1] if j else anchor[:, None].expand(2, 16)
                    full = base[:, None, j] + draft.model.correction(draft.embed(parent))
                    truth = full.gather(2, g.candidates[:, j, None].expand(2, 16, 16))
                    torch.testing.assert_close(g.scores[:, j], truth.float(), atol=1e-6, rtol=1e-5)

    def test_causal_proposals_and_accounting(self):
        draft = toy()
        anchor = torch.tensor([3])
        base = torch.randn(1, 7, 40)
        y = [8, 12, 3, 9, 17, 7, 6, 25, 10]
        x = torch.randn(4, 3+len(y)-1, 16)
        original, checks = table(draft, 3, x, y)
        for rule in RULES:
            a = estimate(draft.markov_head, base, anchor, rule)
            changed = base.clone()
            changed[:, 4:] *= -30
            b = estimate(draft.markov_head, changed, anchor, rule)
            self.assertTrue(torch.equal(a.candidates[:, :4], b.candidates[:, :4]))
            self.assertTrue(torch.equal(a.scores[:, :4], b.scores[:, :4]))
        row = study(draft, 3, x, y, original, checks["direct_calls"],
                    k=16, policies=POLICIES, generate=variants)
        rows = [dict(case=i, stratum=i%2, **deepcopy(row)) for i in range(8)]
        totals, effects, _ = statistics(rows, policies=POLICIES, controls=POLICIES)
        self.assertEqual(len(effects), 30)
        self.assertEqual([r["rule"] for r in totals], list(POLICIES))
        with self.assertRaises(ValueError):
            list(variants(draft.markov_head, base, anchor, 64))
        with self.assertRaises(ValueError):
            estimate(draft.markov_head, base, anchor, "oracle")
