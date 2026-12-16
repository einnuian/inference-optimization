"""Confirm first-miss labels, signed derivatives and exact path costs by enumeration."""
from itertools import product
import math
from types import SimpleNamespace
from unittest import TestCase

import torch

from training.reuse.recovery_value import (Event, REPAIRS, boundaries, classify, evaluate,
                                           minimum_work, repair)

# Recovering the first token skips a very easy next start and can increase work.
EXAMPLE = [Event(1,"absent"), Event(5,"terminal"), Event(1,"pruned"),
           Event(1,"absent"), Event(1,"pruned"), Event(1,"terminal")]


def brute(events,rates,costs):
    total,best = 0.,math.inf
    for bits in product(*[range(2 if e.kind in REPAIRS else 1) for e in events]):
        mass = math.prod(p if bit else 1-p for bit,p in zip(bits,rates,strict=True))
        work,j = 0.,0
        while j<len(events):
            work += costs[j]
            j += events[j].step+bits[j]
        best = min(work,best)
        total += mass*work
    return total,best


class TestRecovery(TestCase):
    def test_all_paths(self):
        out = repair([],0.)
        self.assertEqual((out.work,out.reach,out.benefit),(0.,[1.],[]))
        for n in range(1,8):
            for steps in product(*[range(1,min(4,n-i+1)) for i in range(n)]):
                events = [Event(s,"terminal" if i+s==n else REPAIRS[i%2])
                          for i,s in enumerate(steps)]
                p = [.2+.1*i if v.kind in REPAIRS else 0 for i,v in enumerate(events)]
                costs = [1.+i/4 for i in range(n)]
                out = evaluate(events,p,costs)
                self.assertAlmostEqual(out.work,brute(events,p,costs)[0])
                self.assertEqual(minimum_work(events),brute(events,p,[1]*n)[1])
                for j,e in enumerate(events):
                    if e.kind in REPAIRS:
                        new = p.copy()
                        new[j] = 1.
                        delta = evaluate(events,new,costs).work-out.work
                        self.assertAlmostEqual(delta,(p[j]-1)*out.benefit[j])

    def test_harmful_step(self):
        out = repair(EXAMPLE,0.)
        self.assertEqual(out.work,2)
        self.assertEqual(out.benefit[0],-3)
        self.assertEqual(sum(out.reach[:-1]),out.work)
        self.assertGreater(repair(EXAMPLE,1.).work,2)
        self.assertEqual(repair(EXAMPLE,0.,("pruned",)),out)
        self.assertEqual(minimum_work(EXAMPLE),2)
        for e,p in (([Event(0,"terminal")],[0]),([Event(1,"pruned")],[0]),
                    ([Event(1,"terminal")],[.2]),(EXAMPLE,[0]),(EXAMPLE,[float("nan")]*6)):
            with self.assertRaises(ValueError):
                evaluate(e,p)
        with self.assertRaises(ValueError):
            repair(EXAMPLE,.5,("depth",))

    def test_boundary(self):
        self.assertEqual(classify(1,[-1,2,3],5),"absent")
        self.assertEqual(classify(2,[1,2,3],5),"pruned")
        self.assertEqual(classify(4,[1,2,3],5),"depth")
        self.assertEqual(classify(2,[1,-1,-1],2),"terminal")
        with self.assertRaises(ValueError):
            classify(2,[-1,2,3],5)
        scores = torch.zeros(45,31,16,16)
        scores[:,:,:,0] = 20.
        target = torch.zeros(45,31,dtype=torch.long)
        target[1,0] = -1
        target[2,0] = 1
        item = SimpleNamespace(limits=dict(original=2),table=dict(scores=scores,target=target))
        for nodes in (15,31):
            rows = boundaries(item,nodes)
            self.assertEqual(rows[:3],[Event(nodes+1,"depth"),Event(1,"absent"),Event(1,"pruned")])
            self.assertEqual(rows[-1],Event(1,"terminal"))
        item.limits["original"] += 1
        with self.assertRaises(ArithmeticError):
            boundaries(item)
