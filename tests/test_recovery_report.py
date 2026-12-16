"""Keep unmatched labels, full-depth rounds and terminal checks disjoint."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from test_recovery_value import EXAMPLE
from training.reuse import recovery_report as r


class TestReport(TestCase):
    def test_impact(self):
        v = r.inspect(EXAMPLE)
        self.assertEqual([v[k] for k in ("base","minimum","absent","terminal")],[2,2,1,1])
        self.assertEqual(v["absent_net"],-3)
        self.assertEqual(v["absent_hurt"],1)
        self.assertGreater(v["both_25"],v["base"])
        self.assertEqual(v["pruned_25"],v["base"])
        self.assertEqual(r.inspect([])["base"],0)

    def test_groups(self):
        items = [SimpleNamespace(key=j,stratum=str(j%4),limits={"original":2}) for j in range(24)]
        with patch.object(r,"boundaries",return_value=EXAMPLE):
            cases,totals,effects,paths = r.study("compact","math",128,items)
            self.assertEqual([len(t) for t in (cases,totals,effects,paths)],[48,2,26,48])
            self.assertEqual(paths[1]["steps"],"1 5 1 1 1 1")
            self.assertEqual(paths[1]["kinds"],"atpapt")
            self.assertTrue(all(t["base"]==48 for t in totals))
            self.assertTrue(all(t["saved_pct"]<=0 for t in effects))
            with self.assertRaises(ValueError):
                r.study("compact","math",128,items+[items[0]])
