"""Require matched, stratified comparisons and exact accounting of each candidate path."""
from copy import deepcopy
from unittest import TestCase

import numpy as np

from training.reuse.recovery_summary import CONTRASTS, MODELS, analyze, comparison, draws


def cases():
    refs = {i:(dict(sha=str(i),length=7,split="validation",capped=True),dict(source=i%2))
            for i in range(6)}
    rows = []
    for model in MODELS:
        for i in refs:
            # The larger tree adds a correct token and skips the five-token suffix.
            path = [1,5,1,1,1,1]
            wide = ([2,5,1,1,1,1] if model=="future" and i else path)
            rows.append(dict(model=model,i=i,source=str(i),steps=dict(chain=path,tree15=path,tree31=wide)))
    return rows,refs


class TestRecoverySummary(TestCase):
    def test_paired_sources(self):
        groups = ["a","b","a","c"]
        w = draws(groups,300)
        self.assertTrue(np.array_equal(w,draws(groups,300)))
        self.assertTrue((w[:,[1,3]]==1).all())
        self.assertTrue((w[:,[0,2]].sum(1)==2).all())
        res = comparison([4,8,2,6],[2,4,1,3],w)
        for key in ("low","high","saving_pct","omit_low","omit_high"):
            self.assertEqual(res[key],50.)
        self.assertEqual(res["wins"],4)
        with self.assertRaises(ValueError):
            comparison([4],[3],w)

    def test_complete_tables(self):
        self.assertEqual(len({frozenset(x) for x in CONTRASTS}),len(MODELS)*(len(MODELS)-1)//2)
        tables = analyze(*cases(),trials=400)
        self.assertEqual(len(tables["levels"]),15)
        self.assertEqual(len(tables["comparisons"]),30)
        primary, = [r for r in tables["comparisons"] if r["primary"]]
        self.assertEqual((primary["control"],primary["candidate"]),("immediate","future"))
        self.assertEqual(primary["saved"],-15)
        self.assertEqual((primary["wins"],primary["ties"],primary["losses"]),(0,1,5))
        detail, = [r for r in tables["changes"] if r["primary"]]
        self.assertEqual(detail["longer_add"],5)
        self.assertEqual(detail["longer_saved"],-15)

    def test_alignment(self):
        rows,refs = cases()
        for invalid in (rows[:-1],rows[::-1],rows+[rows[-1]]):
            with self.assertRaises(ValueError):
                analyze(invalid,refs)
        for kind in ("source","step","split","length","exit"):
            altered,other = deepcopy((rows,refs))
            first = altered[0]
            if kind=="source":
                first["source"] = "wrong"
            elif kind=="step":
                first["steps"]["tree31"] = [0]*6
            elif kind=="exit":
                first["steps"]["chain"][-1] = 2
            else:
                other[0][0][kind] = "train" if kind=="split" else 10
            with self.assertRaises(ValueError):
                analyze(altered,other,trials=100)
