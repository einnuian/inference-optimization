"""Check width truncation, policy visibility and group completion accounting."""
from itertools import product
from types import SimpleNamespace
from unittest import TestCase, mock

import torch

from training.reuse import quartet_width as q


def answer(key, n):
    return q.Answer(key, [[2.]+[0.5]*7 for _ in range(n)], [[1]*8 for _ in range(n)], n)


class TestWidth(TestCase):
    def test_widths(self):
        g = [[1.]*8]*4
        self.assertEqual(q.allocate("mass", 16, g, [0]*4, 0), [16]*4)
        self.assertEqual(q.allocate("history", 16, g, [1, 2, 2, 3], 1), [40, 8, 8, 8])
        self.assertEqual(q.allocate("equal_reuse", 32, g[:3], [1]*3, 1), [48, 40, 40])
        self.assertEqual(q.allocate("equal_reuse", 32, g[:1], [1], 1), [64])
        for base, rule, size in product(q.BASE, q.RULES, range(1, 5)):
            widths = q.allocate(rule, base, g[:size], [1]*size, 1)
            self.assertEqual(len(widths), size)
            self.assertTrue(all(x in q.WIDTHS for x in widths))
            self.assertEqual(sum(widths), min(size*64, base*(4 if rule.endswith("_reuse") else size)))
        with self.assertRaises(ValueError):
            q.allocate("mass", 16, [[1.]*7+[2.]], [0], 0)
        with self.assertRaises(ValueError):
            q.allocate("relative", 32, [[0.]*8], [0], 0)

    def test_mass_optimum(self):
        g = [[(1/(j+1))**i for j in range(8)] for i in [1, 2, 3, 4]]
        def value(bs):
            return sum(sum(x[:b]) for x,b in zip(g,bs,strict=True))
        for base in q.BASE:
            best = max(value(bs) for bs in product(range(1,9),repeat=4) if sum(bs)*8 == 4*base)
            actual = q.allocate("mass", base, g, [0]*4, 0)
            self.assertAlmostEqual(best, value([a//8 for a in actual]))

    def test_group_accounting(self):
        group = [answer(i, i) for i in range(4)]
        r = q.simulate(group, 16, "fixed")
        self.assertEqual((r["rounds"], r["active"], r["rows"], r["lower"]), (3, 6, 96, 3))
        self.assertEqual(q.simulate(group, 16, "equal_reuse")["rows"], 192)
        self.assertEqual(q.simulate([answer(i, 0) for i in range(4)], 16, "fixed")["rounds"], 0)
        with self.assertRaises(ValueError):
            q.simulate(group[:3], 16, "mass")
        with self.assertRaises(ValueError):
            q.simulate([answer(1,1)]*4, 16, "mass")

    def test_future_lengths_hidden(self):
        traces = []
        actual = q.allocate
        def watch(*args):
            traces.append(args)
            return actual(*args)
        with mock.patch.object(q, "allocate", watch):
            q.simulate([answer(i, 2) for i in range(4)], 16, "history")
            q.simulate([answer(i, 2+i) for i in range(4)], 16, "history")
        self.assertEqual(traces[:2], traces[2:4])

    def test_compile(self):
        gen = torch.Generator().manual_seed(14)
        for depth in (7,31):
            for uniform in (False, True):
                scores = torch.randn(25,depth,16,16,generator=gen)*int(not uniform)
                target = torch.randint(-1, 16, (25,depth), generator=gen)
                target[0,:] = 0
                x = SimpleNamespace(key=1, table=dict(scores=scores, target=target), limits={})
                packed = q.reference(scores.log_softmax(-1), 31)
                calls = q.progress_on_reference(packed, target, torch.arange(25,0,-1)).tolist()
                x.limits["original"] = len(q.visits(calls))
                a = q.compile_answer(x)
                self.assertEqual([k[3] for k in a.advance], calls)
                self.assertLessEqual(a.oracle, len(q.visits(calls)))
                self.assertEqual(a.advance[-1], [1]*8)
                self.assertTrue(all(row == sorted(row) for row in a.advance))
                x.limits["original"] += 1
                with self.assertRaises(ValueError):
                    q.compile_answer(x)
        self.assertEqual(q.compile_answer(SimpleNamespace(key=8, table={}, limits={"original":0})).oracle, 0)

    def test_analysis(self):
        from training.reuse import quartet_report as r
        items = [SimpleNamespace(key=i, limits={"original":i+1}) for i in range(24)]
        with mock.patch.object(r, "compile_answer", side_effect=lambda x: answer(x.key, x.key+1)):
            rows, summary = r.analyze(items[::-1])
            self.assertEqual(len(rows), 2*6*len(q.RULES))
            self.assertEqual(len(summary), 24)
            for row in summary:
                self.assertEqual(row["rounds"], 84)
                self.assertEqual(row["active"], 300)
                self.assertEqual(row["rounds_saved_pct"], 0.)
            with self.assertRaises(ValueError):
                r.analyze(items[1:]+[items[1]])
            with self.assertRaises(ValueError):
                r.compare(rows[:3], rows[1:4])
