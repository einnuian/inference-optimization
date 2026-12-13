"""Check causal history, the gain location and a matched original training loss."""
from copy import deepcopy
from unittest import TestCase

import torch

from test_compact import Frozen, TOY, ROW
from training.reuse.continuation import Continuation
from training.reuse.score_loss import prepare, objective
from training.reuse.score_memory import ARMS, ScoreMemory, inverse_rms
from training.reuse.supervision import distill


class TestScoreMemory(TestCase):
    def setUp(self):
        torch.manual_seed(178)
        self.teacher = Frozen()
        self.base = Continuation("same-row", TOY)

    def make(self, mode):
        model = ScoreMemory(mode, TOY)
        model.load_state_dict(self.base.state_dict())
        return model

    def test_initial_equivalence_and_original_gradients(self):
        r = prepare(self.teacher, ROW, 8, TOY)
        ref, stats = distill(self.base, self.teacher, ROW, r.cuts, "prefix")
        ref.backward()
        for arm in ARMS:
            m = self.make(arm)
            value, measured = objective(m, self.teacher.head, r)
            self.assertTrue(torch.equal(measured, stats))
            self.assertTrue(torch.equal(value, ref))
            value.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))
            if arm == "original":
                for p, q in zip(m.parameters(), self.base.parameters(), strict=True):
                    self.assertTrue(torch.equal(p.grad, q.grad))
        self.assertTrue(all(p.grad is None for p in self.teacher.parameters()))

    @torch.no_grad()
    def test_change_only_the_value_not_weights_or_future_access(self):
        self.base.gate.weight.normal_()
        self.base.final.weight.uniform_(.5, 1.5)
        features = [torch.randn(11, TOY.target) for _ in range(3)]
        where = torch.tensor([5])
        emb = torch.randn(1, TOY.target)
        later = deepcopy(features)
        for h in later:
            h[5:] = 1000*torch.randn_like(h[5:])
        changed = deepcopy(features)
        changed[-1] = -changed[-1]
        parts = {}
        for arm in ARMS:
            m = self.make(arm)
            value = m(m.memory(features), where, emb)
            self.assertTrue(torch.equal(value, m(m.memory(later), where, emb)))
            self.assertEqual(torch.equal(value, m(m.memory(changed), where, emb)), arm != "scores")
            parts[arm] = m.components(m.memory(features), where, emb)
        for k in range(4):
            self.assertTrue(torch.equal(parts["separate"][k], parts["scores"][k]))
        self.assertFalse(torch.equal(parts["separate"][-1], parts["scores"][-1]))
        with self.assertRaises(ValueError):
            m.memory(features[:-1])
        with self.assertRaises(ValueError):
            self.make("other")

    @torch.no_grad()
    def test_project_prior_scores_instead_of_a_full_vocabulary_product(self):
        self.base.gate.weight.normal_()
        self.base.final.weight.uniform_(.5, 1.5)
        m = self.make("scores").double()
        features = [torch.randn(16, TOY.target, dtype=torch.float64) for _ in range(3)]
        y = m.memory(features)
        index = torch.tensor([1, 5, 9, 15])
        emb = torch.randn(4, TOY.target, dtype=torch.float64)
        x, base, gate, a, history = m.components(y, index, emb)
        dense = self.teacher.double().head(m(y, index, emb))
        w = self.teacher.head.weight
        folded = (w * m.final.weight) @ m.project.weight
        earlier = features[-1]
        saved = self.teacher.head(earlier)*inverse_rms(earlier)
        ids = (index[:, None]+torch.arange(-TOY.window, 0)).clamp_min(0)
        adjusted = x @ folded.T + gate*(a @ saved[ids])
        result = adjusted*inverse_rms(base+gate*history, m.final.eps)
        torch.testing.assert_close(dense, result, rtol=1e-10, atol=1e-10)

    def test_short_reply_and_label_cap(self):
        for n in (1, 9, 63, 65, 1024):
            row = dict(ROW, completion_ids=[i%17 for i in range(n)])
            r = prepare(self.teacher, row, 29, TOY)
            self.assertEqual(len(r.cuts), min(n, 64))
            self.assertEqual(int(r.full.valid.sum()), sum(min(n-i, 7) for i in r.cuts))
            self.assertEqual(len(r.states[-1]), n+len(row["prompt_ids"]))
