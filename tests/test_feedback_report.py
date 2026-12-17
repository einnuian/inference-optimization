"""Check paired development cohorts and summary accounting."""
import unittest

from training.reuse.feedback_report import GROUPS, POLICIES, PRIMARY, summarize


class Reporting(unittest.TestCase):
    def make(self, tag):
        model, group, d, cap = tag
        n, bands = (30, 10) if group == "mixed" else (24, 4)
        return [dict(model=model, group=group, depth=d, cap=cap, policy=p, index=i,
                     length=105, calls=10-int(p == "credit"), stratum=i%bands,
                     saved=int(p == "credit"), added=0, switches=1, use_half=8,
                     half_longer=3, original_longer=2, credit=2, delayed=1, peak=2,
                     stop_one=14, stop_early=9, hindsight=8)
                for i in range(n) for p in POLICIES]

    def test_intervals_and_coverage(self):
        for tag in GROUPS:
            totals, pairs = summarize(tag, self.make(tag)[::-1])
            self.assertEqual(len(totals), len(POLICIES))
            self.assertEqual(len(pairs), len(POLICIES)-1)
            self.assertEqual(sum(x["primary"] for x in pairs), 2*int(tag in PRIMARY))
            for r in pairs:
                self.assertEqual(r["low"], 10)
                self.assertEqual(r["saved_pct"], 10)
                self.assertEqual(r["source_high"], 10 if tag[1] == "mixed" else "")

    def test_failures(self):
        tag = ("spine","mixed",31,128)
        a = self.make(tag)
        for wrong in (a[:-1], a+[a[0]], [dict(a[0],stratum=3)]+a[1:],
                      [dict(a[0],length=99)]+a[1:], [dict(a[0],added=1)]+a[1:]):
            with self.assertRaises(ValueError):
                summarize(tag, wrong)
