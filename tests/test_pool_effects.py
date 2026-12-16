"""Check the complete trajectories and the direction of the primary contrast."""
from copy import deepcopy
from unittest import TestCase

from training.reuse.pool_codes import POLICIES
from training.reuse.pool_effects import tables, verify_case


def sample(i, change=True):
    first = dict(calls=3, present=5, common_gain=0, longer=0, shorter=0, steps=[1,2,1,1])
    second = dict(calls=2, present=6, common_gain=1, longer=1, shorter=0, steps=[2,2,2,1])
    results = {k:deepcopy(second if k=="distribution" and change else first) for k in POLICIES}
    return dict(case=i, stratum=i%2, anchors=4, results=results,
                stats=dict(absent_anchor=1,pruned_different=1))


class PoolEffects(TestCase):
    def test_crosscheck(self):
        row = sample(0)
        args = ([1,2,1,1],"appt",0)
        verify_case(row,*args)
        for k,v in (("common_gain",0), ("calls",3), ("longer",0), ("shorter",1),
                    ("steps",[1,2,2,2]), ("present",11)):
            bad = deepcopy(row)
            bad["results"]["distribution"][k] = v
            with self.assertRaises(ValueError):
                verify_case(bad,*args)
        for key in ("oracle_returns","path_gains","absent_same","pruned_anchor"):
            bad = deepcopy(row)
            bad["stats"][key] = 1
            with self.assertRaises(ValueError):
                verify_case(bad,*args)
        with self.assertRaises(ValueError):
            verify_case(row,*args[:2],1)
        with self.assertRaises(ValueError):
            verify_case(row,args[0],"pppt",0)

    def test_pairs(self):
        summary, meta = tables([sample(i,i!=7) for i in range(8)])
        pairs = summary["pairs"]
        self.assertEqual(len(pairs),15)
        self.assertEqual(sum(p["primary"] for p in pairs),1)
        p = next(p for p in pairs if p["primary"])
        self.assertEqual((p["control"],p["policy"]),("path","distribution"))
        self.assertEqual((p["wins"],p["ties"],p["losses"]),(7,1,0))
        self.assertEqual((p["base"],p["calls"],p["saved"]),(24,17,7))
        self.assertAlmostEqual(p["omit_low"],100*6/21)
        self.assertAlmostEqual(p["omit_high"],100/3)
        self.assertAlmostEqual(p["break_even_ratio"],24/17)
        self.assertEqual(sum(x["distribution"] for x in summary["groups"]),17)
        self.assertEqual(meta["pruned_different"],8)
