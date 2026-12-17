"""Check each shape and reconcile the per-request and group clocks."""
from types import SimpleNamespace
from unittest import TestCase, mock

from training.reuse import hardware_width as h
from training.reuse.quartet_width import Answer, simulate


def draft(i, n):
    return Answer(i, [[1.]*8]*n,
                  [[min(n-j, k) for k in range(1,9)] for j in range(n)], 1 if n else 0)


class SupportedWidths(TestCase):
    def test_fixed(self):
        group = [draft(i, n) for i,n in enumerate((2, 37, 1, 0))]
        for base in (16, 32):
            expected = simulate(group, base, "fixed")
            actual = h.measure(group, (base,)*4)
            self.assertEqual({k:actual[k] for k in expected}, expected)
        for name, row in h.SCHEDULES.items():
            result = h.measure(group, row)
            self.assertEqual(sum(result[f"live_{k}"] for k in range(1,5)), result["rounds"])
            if name.startswith("total"):
                limit = int(name.removeprefix("total"))
                self.assertEqual(row, tuple(max(w for w in h.SUPPORTED if k*w<=limit) for k in range(1,5)))

    def test_limits(self):
        group = [draft(i, 4) for i in range(4)]
        for plan in ((8,16,24,32), (64,64,48,32), (16,16,16), (16,16,16,64)):
            with self.assertRaises(ValueError):
                h.measure(group, plan)

    def test_summary(self):
        data = [SimpleNamespace(key=i, limits={"original": 1}) for i in range(24)]
        with mock.patch.object(h, "compile_answer", side_effect=lambda x:draft(x.key,4)):
            detail, stats = h.screen(data)
            self.assertEqual(len(detail), 6*len(h.SCHEDULES))
            self.assertEqual(len(stats), 2*len(h.SCHEDULES))
            self.assertEqual(max(r["active"] for r in stats), 96)
            with self.assertRaises(ValueError):
                h.screen(data[:20])
