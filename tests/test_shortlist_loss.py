"""The candidate vocabulary supervises training only and keeps the full baseline."""
from copy import deepcopy
import unittest

import torch

from test_compact import Frozen, ROW, TOY
from training.refresh_warmup import sample_cuts
from training.reuse.compact import Compact
from training.reuse.shortlist_loss import (
    RULES, coverage, plan, read_reply, support, restricted, objective, conditional)
from training.reuse.supervision import distill


class ShortlistTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(42)
        self.model, self.teacher = Compact(TOY), Frozen()
        self.row = dict(ROW, completion_ids=[i % 17 for i in range(120)])
        self.head = self.teacher.get_output_embeddings()

    def test_nested_and_equal_work(self):
        for n in (1, 4, 63, 64, 65, 75, 256, 512, 4096):
            for cursor in (0, 81, 2047):
                p = plan(n, cursor)
                self.assertEqual(list(p.primary), sample_cuts(n, 64, 42, cursor))
                self.assertEqual(p.new, tuple(x for x in sample_cuts(n, 512, 42, cursor)[64:]
                                              if x+7 <= n))
                self.assertEqual(len(p.repeat), len(p.new))
                self.assertTrue(set(p.repeat) <= set(p.primary))
                self.assertFalse(set(p.primary) & set(p.new))
                self.assertTrue(all(x+7 <= n for x in p.repeat+p.new))
                self.assertEqual(coverage(p.primary+p.repeat, n), coverage(p.primary, n))
                self.assertLessEqual(p.multiplier, 1.)
        self.assertEqual(coverage((1, 3, 7), 10), 9)
        for args in [(0, 42), (52, -1), (10., 0)]:
            with self.assertRaises(ValueError):
                plan(*args)

    def test_first_index_wins_ties(self):
        x = torch.tensor([[3., 3., 3., 1.], [1., 1., 0., 5.]])
        self.assertEqual(support(x).tolist(), [0, 1, 3])
        with self.assertRaises(ValueError):
            support(x[:, :1])

    def test_full_primary_objective_matches_reference(self):
        a = deepcopy(self.model)
        p = read_reply(self.teacher, self.row, 53, TOY)
        loss, stats, extra = objective(a, self.head, p, "original")
        ref, metrics = distill(self.model, self.teacher, self.row, list(p.plan.primary), "prefix")
        torch.testing.assert_close(loss, ref, rtol=0., atol=0.)
        torch.testing.assert_close(metrics, stats, rtol=0., atol=0.)
        self.assertEqual(float(extra), 0.)
        loss.backward()
        ref.backward()
        for x, y in zip(self.model.parameters(), a.parameters(), strict=True):
            torch.testing.assert_close(x.grad, y.grad, rtol=0., atol=0.)

    def test_conditional_scores_and_gradients(self):
        self.assertTrue(all(x.grad is None for x in self.teacher.parameters()))
        p = read_reply(self.teacher, self.row, 32, TOY)
        ids = torch.tensor([0, 3, 7, 8, 11])
        w = p.extra["new"]
        scores = []
        for compressed in (True, False):
            model = deepcopy(self.model)
            x = model(model.memory(p.features), w.anchors, w.previous[:, 0])
            if compressed:
                z = restricted(model, self.head, x, w.previous, ids)
            else:
                z = (self.head(x)+model.correction(w.previous)).index_select(-1, ids)
            cond = conditional(self.head(w.hidden).index_select(-1, ids), z, x, w.hidden)
            cond.backward()
            scores.append((z, cond, *[t.grad for t in model.parameters()]))
        for a, b in zip(*scores, strict=True):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
        self.assertTrue(all(x.grad is None for x in self.teacher.parameters()))

    def test_shared_support_and_targets(self):
        p = read_reply(self.teacher, self.row, 5, TOY)
        expected = torch.cat([self.head(w.hidden).flatten(0, 1) for w in p.extra.values()])
        self.assertEqual(p.ids.tolist(), support(expected).tolist())
        self.assertEqual(p.distinct, coverage(p.plan.new + p.plan.repeat, 120))
        main = objective(self.model, self.head, p, "original")[0]
        for rule, w in p.extra.items():
            self.assertTrue(w.valid.all())
            self.assertFalse(w.teacher.requires_grad)
            self.assertEqual(p.ids[w.teacher.argmax(-1)].tolist(), self.head(w.hidden).argmax(-1).tolist())
            value, _, aux = objective(self.model, self.head, p, rule)
            torch.testing.assert_close(value, (main + p.plan.multiplier*aux)/(1+p.plan.multiplier))
        with self.assertRaises(ValueError):
            objective(self.model, self.head, p, "both")

    def test_no_extra_windows(self):
        p = read_reply(self.teacher, ROW, 5, TOY)
        self.assertIsNone(p.ids)
        for rule in RULES[1:]:
            torch.testing.assert_close(objective(self.model, self.head, p, rule),
                                       objective(self.model, self.head, p, "original"))
        with self.assertRaises(ValueError):
            read_reply(self.teacher.requires_grad_(True), self.row, 0, TOY)

    def test_future_targets_cannot_change_current_draft_state(self):
        def state(row, start):
            p = read_reply(self.teacher, row, 13, TOY)
            w = p.extra["new"]
            index = p.plan.new.index(start)
            s = slice(index, index+1)
            return self.model(self.model.memory(p.features), w.anchors[s], w.previous[s, 0])
        cut = plan(120, 13).new[0]
        changed = dict(self.row, completion_ids=self.row["completion_ids"][:cut]+[2]*(120-cut))
        torch.testing.assert_close(state(self.row, cut), state(changed, cut), rtol=0., atol=0.)
