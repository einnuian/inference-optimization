"""Check the sign, pairing and provenance of the call-count comparison."""
from pathlib import Path
import unittest

import numpy as np

from training.reuse.leaf_report import paired, resample, run


class LeafReport(unittest.TestCase):
    def test_fractional_counts_and_finite_draws(self):
        w = resample(list(range(4))*6, count=200)
        a = np.arange(1,25)
        b = a+.2*np.cos(a)
        with np.errstate(all="raise"):
            d = paired(a,b,w)
        check = [100*sum(t*(x-y) for t,x,y in zip(row,a,b,strict=True))/sum(row*a) for row in w]
        np.testing.assert_allclose([d["low"],d["high"]],np.quantile(check,[.025,.975]))

    def test_weights_preserve_group_sizes(self):
        w = resample([1, 2, 2, 3, 3, 3])
        self.assertTrue((w[:, 0] == 1).all())
        self.assertTrue((w[:, 1:3].sum(1) == 2).all())
        self.assertTrue((w[:, 3:].sum(1) == 3).all())
        self.assertTrue(np.array_equal(w, resample([1, 2, 2, 3, 3, 3])))

    def test_ratio_of_totals_and_invalid_reference(self):
        w = resample([0, 0, 1, 1])
        result = paired([3, 1, 2, 4], [2, 2, 2, 3], w)
        self.assertEqual(result["saved_pct"], 10.)
        self.assertEqual([result[k] for k in ("wins", "ties", "losses")], [2, 1, 1])
        with self.assertRaises(ValueError):
            paired([0]*4, [1]*4, w)
        with self.assertRaises(ValueError):
            paired([1]*3, [1]*4, w)

    def test_development_receipts(self):
        path = Path(__file__).resolve().parents[1]/"measurements/results/qwen3-draft-reuse"
        if not path.exists():
            self.skipTest("Measurement files are kept outside cluster code releases")
        rows = run(path/"leaf-policies-14455545.csv", path/"search-limits.csv")
        self.assertEqual(len(rows), 80)
        small = [s for s in rows if s["ranking"] == "half" and s["policy"] == "future"]
        self.assertEqual([(s["start"], s["calls"]) for s in small], [(447, 446), (561, 560), (506, 501), (497, 490)])
        self.assertEqual(small[0]["length_wins"], 1)
        self.assertEqual(small[0]["start_losses"], 1)
