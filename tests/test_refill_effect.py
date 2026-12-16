"""Check the published trajectories and the all-at-once arrival convention."""
from pathlib import Path
from unittest import TestCase

from training.reuse.refill_effect import timing,compare


class TestService(TestCase):
    def test_staggered(self):
        jobs = [1,1,1,5]*6
        self.assertEqual(timing(jobs,4),dict(rounds=30,wait=300,completion=348))
        self.assertLess(timing(jobs,24)["rounds"],30)
        self.assertEqual(timing([0]*24,8),dict(rounds=0,wait=0,completion=0))
        with self.assertRaises(ValueError):
            timing(jobs[:-1],8)

    def test_archived(self):
        folder = Path(__file__).resolve().parents[1]/"measurements/results/qwen3-draft-reuse"
        if not (folder/"arrivals-math-14457199.csv").exists():
            self.skipTest("Use the checkout containing the measurement tables")
        data = list(compare(folder))
        self.assertEqual(len(data),288)
        for model,summary in (("spine",[198,124,2882,1634]),("compact",[772,518,11211,6750])):
            rows = [r for r in data if r["schedule"]=="fixed32" and r["model"]==model]
            b = [r for r in rows if r["wave"]==4]
            f = [r for r in rows if r["wave"]==24]
            for x,y in zip(b,f,strict=True):
                self.assertEqual((x["first"],x["reverse"]),(y["first"],y["reverse"]))
                self.assertLess(y["rounds"],x["rounds"])
                self.assertLess(y["completion"],x["completion"])
            self.assertEqual([b[0]["rounds"],f[0]["rounds"],b[0]["completion"],f[0]["completion"]],summary)
