"""Require exact original scores before comparing shared alternative token lists."""
from copy import deepcopy
from unittest import TestCase

import torch

from test_committed_grid import toy
from training.reuse.committed_grid import table
from training.reuse.pool_replay import POLICIES, alternatives, prediction, study
from training.reuse.pool_run import statistics


class TestPoolReplay(TestCase):
    def test_original_and_trajectories(self):
        draft = toy()
        x = torch.randn(4,12,16)
        y = [13,10,5,20,14,2,30,6,9,11,3]
        data,checks = table(draft,2,x,y)
        row = study(draft,2,x,y,data,checks["direct_calls"],k=32)
        self.assertEqual(row["results"]["recursive"]["calls"],checks["direct_calls"])
        rows = [dict(case=i,stratum=i%2,**deepcopy(row)) for i in range(8)]
        total,effects,_ = statistics(rows)
        self.assertEqual(len(total),len(POLICIES))
        self.assertEqual(len(effects),4*(len(POLICIES)-1))
        self.assertEqual(total[0]["common_gain"],0)
        self.assertEqual(total[0]["gains"],0)
        with self.assertRaises(ValueError):
            statistics(rows+rows[:1])
        rows[0]["results"]["wide"]["calls"] += 1
        with self.assertRaises(ValueError):
            statistics(rows)
        data["scores"] = data["scores"].clone()
        data["scores"][0,0,0,0] += .5
        with self.assertRaises(ArithmeticError):
            study(draft,2,x,y,data,checks["direct_calls"],k=32)

    def test_what_the_proposal_can_see(self):
        draft = toy()
        x = torch.randn(4,10,16)
        y = [1,6,23,7,8,9,30]
        def compute(x,y,i):
            arg = torch.tensor([y[i]])
            base = prediction(draft,x[:-1,:4+i],arg)
            return list(alternatives(draft.markov_head,base,arg,32))
        for i in (0,2,5):
            changed = x.clone()
            changed[-1] -= 9.
            changed[:,4+i:] = torch.randn_like(changed[:,4+i:])
            alt = y[:i+1]+[9]*(len(y)-i-1)
            result = compute(x,y,i)
            self.assertEqual(tuple(k for k,*_ in result),POLICIES)
            for (a,c,p),(b,d,q) in zip(result,compute(changed,alt,i),strict=True):
                self.assertEqual(a,b)
                self.assertTrue(torch.equal(c,d))
                self.assertTrue(torch.equal(p,q))
