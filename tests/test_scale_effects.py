"""Check paired comparisons and reject changed prefixes."""
from unittest import TestCase
import torch

from training.reuse.scale_effects import SHAPES, compare, inspect, pairs
from training.reuse.scale_grid import RULES, changes, grid
from training.reuse.route_study import limits


class Effects(TestCase):
    def test_pairing(self):
        def build(name, n, bands):
            return [dict(group=name, width=w, depth=d, index=i, stratum=i%bands, length=128,
                         original=10, chain=12, fixed=11, confidence=10, half=9,
                         choose_two=8, choose_four=7, choose_shortlist=6)
                    for w, d in SHAPES for i in range(n)]
        for k, n, b in (("mixed", 30, 10), ("math", 24, 4)):
            rows = build(k, n, b)
            data = list(compare(k, rows[::-1]))
            self.assertEqual(len(data), len(set(pairs())))
            self.assertEqual(data[1]["saved_pct"], 10)
            self.assertEqual(data[1]["source_low"], 10 if k == "mixed" else "")
            self.assertEqual(data[1]["wins"], n)
            for bad in (rows[:-1], rows+[rows[0]], [dict(rows[0], stratum=1), *rows[1:]]):
                with self.assertRaises(ValueError):
                    list(compare(k, bad))

    def test_recomputed(self):
        gen = torch.Generator().manual_seed(12)
        y = list(range(14))
        tables = {str(d): grid(torch.arange(16).expand(13, d, 16),
                    torch.randn(13, d, 16, 16, generator=gen), y, d) for d in (15, 31)}
        routes = {}
        for d, t in tables.items():
            counts = limits(t, 128)
            delta = dict(scores=0, candidates=0, trees=0, advances=0)
            routes[d] = {k: dict(calls=counts[k], table_calls=counts[k], same_route=True,
                                  differences=delta.copy()) for k in RULES}
        record = dict(teacher=dict(departures=[0]), audit=routes,
                      changes=changes(tables["15"], tables["31"]))
        rows, checked = inspect({}, y, record, tables)
        self.assertEqual(len(rows), 4)
        self.assertEqual(checked["departures"], 1)
        routes["31"]["half"]["differences"]["scores"] = 1
        with self.assertRaises(ValueError):
            inspect({}, y, record, tables)
        with self.assertRaises(ValueError):
            inspect({}, y[:-1]+[2], record, tables)
