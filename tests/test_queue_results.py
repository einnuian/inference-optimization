"""Verify service accounting with failed answers, duplicate controls and multiple waves."""
from copy import deepcopy
from unittest import TestCase

from test_queue_plan import DATA
from training.reuse.queue_plan import EVALUATION, CONTROLS, header, trial_order
from training.reuse.queue_results import compare, margins, reconcile, resamples

INPUT = dict(DATA,cap=100)
POLICIES = dict(CONTROLS,profiled=CONTROLS["fixed32"])


def instant(key):
    # A legal response can end at the first token. Every request then occupies slot zero.
    n = len(key["indices"])
    return dict(header(INPUT,key), first=[i+.2 for i in range(n)],
                admitted=[[0,i+.1] for i in range(n)],owners=[0]*n,
                done=[i+.3 for i in range(n)],rounds=[],ids=[[63]]*n,steps=[[] for _ in range(n)],
                seconds=n*(1 if key["method"]=="profiled" else 2))


def records():
    single = [instant(dict(method="serial",indices=[i])) for i in EVALUATION]
    timed = list(map(instant,trial_order()))
    return single, timed, deepcopy(timed[:len(timed)//2])


class TestCosts(TestCase):
    def test_tokens_and_group_identity(self):
        single,timed,checks = records()
        self.assertEqual(reconcile(INPUT,POLICIES,single,timed,checks),[[63]]*24)
        with self.assertRaises(ValueError):
            reconcile(INPUT,POLICIES,single,timed,checks[:-1])
        with self.assertRaises(ValueError):
            reconcile(INPUT,POLICIES,single,timed[::-1],checks)
        two = dict(INPUT,eos=[62,63])
        checks[-1]["ids"] = [[62]]*24
        with self.assertRaises(ArithmeticError):
            reconcile(two,POLICIES,single,timed,checks)

    def test_failures_and_calibration(self):
        _,timed,_ = records()
        out = compare(timed,dict(policies=POLICIES),["correct"]*12+["wrong"]*10+["capped"]*2,5.)
        self.assertEqual(len(out),2*len(POLICIES))
        for r in out:
            self.assertEqual((r["requests"],r["tokens"],r["correct"],r["capped"]),(48,48,24,4))
            self.assertAlmostEqual(r["first_s"],(r["arrivals"]-1)/2+.2)
            if r["method"]=="profiled":
                self.assertEqual(r["gpu_s_per_correct"],2.)
                self.assertEqual(r["vs_best_fixed"]["break_even_requests"],5)
                self.assertEqual(r["vs_best_fixed"]["saving_pct"],50)
                self.assertEqual(r["vs_best_fixed"]["low"],50 if r["arrivals"]==4 else None)
        self.assertTrue(all(r["gpu_s_per_correct"] is None for r in
                            compare(timed,dict(policies=POLICIES),["wrong"]*24,5.)))

    def test_pair_control(self):
        self.assertEqual(sum(ways for _,ways in resamples()),6**6)
        d = margins(dict(a=[4,2]*3,b=[2,4]*3,c=[3]*6),"c",("a","b"))
        self.assertEqual(d["saving_pct"],0.)
        self.assertLess(d["low"],0)
        self.assertEqual(d["high"],0.)
