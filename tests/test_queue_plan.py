"""Validate the split, device-specific choices and crossover design."""
from collections import Counter
from copy import deepcopy
from unittest import TestCase

from training.reuse.queue_plan import (CALIBRATION, EVALUATION, CONTROLS, QUARTETS,
                                       header, options, probes, select, trial_order)

DATA = dict(eos=[63], inputs=[[j] for j in range(32)])


def serial(i):
    return dict(header(DATA, dict(indices=[i],method="serial")),
                admitted=[[0,.01]],owners=[0],first=[.02],done=[.8],seconds=1.,
                rounds=[[1,1,.4,.9]],ids=[[i,63]],steps=[[[0,0,1,0,[],[63],[]]]])


def probe(key):
    n,w = len(key["indices"]), key["method"]
    duration = 1. + (w!=(64,48,16,8)[n-1])
    return dict(header(DATA,key), admitted=[[0,i+.1] for i in range(n)],
                owners=list(range(n)), first=[i+.2 for i in range(n)],
                done=[n+.5]*n,seconds=n+duration+10*w,rounds=[[n,w,n,n+duration]],
                ids=[[i,63] for i in key["indices"]], steps=[[[w-1,0,1,0]] for _ in range(n)])


class TestPlan(TestCase):
    def test_balance(self):
        for seq in (list(probes()), list(trial_order())):
            mid = len(seq)//2
            for j, (a,b) in enumerate(zip(seq[:mid],reversed(seq[mid:]),strict=True)):
                self.assertEqual(a["order"],j)
                self.assertEqual(b,dict(a,order=mid-1-j,repeat=1))
        counts = Counter((len(r["indices"]),r["method"],i) for r in probes() for i in r["indices"])
        self.assertEqual({i for n,w,i in counts},set(CALIBRATION))
        for n in range(1,5):
            self.assertEqual({counts[n,w,i] for i in CALIBRATION for w in options(n)},
                             {6 if n==3 else 2})
        for name in list(CONTROLS)+["profiled"]:
            rows = [r["indices"] for r in trial_order() if r["repeat"]==0 and r["method"]==name]
            self.assertEqual(rows,QUARTETS+[EVALUATION])
            self.assertEqual(sum(rows[:-1],[]),EVALUATION)

    def test_minimum(self):
        refs, rows = [serial(i) for i in CALIBRATION], list(map(probe,probes()))
        out = select(DATA,refs,rows)
        self.assertEqual(out["policies"]["profiled"],[64,48,16,8])
        self.assertEqual(len(out["totals"]),16)
        self.assertEqual(out["probe_seconds"],sum(r["seconds"] for r in rows))
        tied = deepcopy(rows)
        for r in tied:
            r["rounds"][0][3] = r["rounds"][0][2]+1
        self.assertEqual(select(DATA,refs,tied)["policies"]["profiled"],[8]*4)
        with self.assertRaises(ValueError):
            select(DATA,refs,rows[:-1])
        for key,val in (("order",99),("method",29),("prompts","b"*64),("indices",[9])):
            with self.assertRaises(ValueError):
                select(DATA,refs,[dict(rows[0], **{key:val})]+rows[1:])
        rows[-1]["ids"][0][0] = 25
        with self.assertRaises(ArithmeticError):
            select(DATA,refs,rows)

    def test_invalid_tokens(self):
        refs, rows = [serial(i) for i in CALIBRATION], list(map(probe,probes()))
        refs[0]["steps"][0][0][5] = [151936]
        with self.assertRaises(ValueError):
            select(DATA,refs,rows)
