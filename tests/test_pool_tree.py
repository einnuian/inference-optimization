"""Check predecessor averaging, lane gathers and the unrestricted tree by enumeration."""
from itertools import product
from unittest import TestCase

import torch

from test_committed_grid import toy
from training.reuse.pool_tree import (Pool, choose, compact_pool, marginals, narrow,
                                       progress, scan, wide_progress)


class TestPool(TestCase):
    def test_markov_distribution(self):
        torch.manual_seed(712)
        for d in (1,2,3,4,5):
            x = torch.randn(2,d,3,3,dtype=torch.float64).softmax(-1)
            expect = torch.zeros(2,d,3,dtype=torch.float64)
            for seq in product(range(3),repeat=d):
                prev = 0
                prob = 1.
                for j,token in enumerate(seq):
                    prob = prob*x[:,j,prev,token]
                    prev = token
                for j,token in enumerate(seq):
                    expect[:,j,token] += prob
            torch.testing.assert_close(marginals(x),expect)
            torch.testing.assert_close(scan(x),expect)
            torch.testing.assert_close(expect.sum(-1),torch.ones_like(expect[:,:,0]))

    def test_greedy_and_mass(self):
        # The two less likely parents both support candidate 2 in slot 2.
        p = torch.tensor([[[[.4,.35,.25]]*3,[[.9,.05,.05],[.01,.01,.98],[.01,.01,.98]]]])
        x = Pool(torch.arange(3).expand(1,2,3),p[:,:,0],p.log())
        self.assertEqual(choose(x,"greedy",1).tolist(),[[[0],[0]]])
        self.assertEqual(choose(x,"marginal",1).tolist(),[[[0],[2]]])
        for rule in ("base","greedy","marginal"):
            indices = choose(x,rule,2)
            ids,v = narrow(x,indices,preserve=True)
            ids2,q = narrow(x,indices,preserve=False)
            self.assertTrue(torch.equal(ids,ids2))
            self.assertTrue((v.exp().sum(-1)<1.).all())
            torch.testing.assert_close(q.exp().sum(-1),torch.ones_like(q[...,0]))
            for j,a,b in product(range(2),repeat=3):
                prev = 0 if j==0 else indices[0,j-1,a]
                self.assertAlmostEqual(float(v[0,j,a,b].exp()),float(p[0,j,prev,indices[0,j,b]]),places=6)

    def test_compact_projection(self):
        net = toy()
        anchors = torch.tensor([1,18])
        z = torch.randn(2,7,40)
        pool = compact_pool(net.markov_head,z,anchors,32)
        for j in range(7):
            prev = pool.tokens[:,j-1] if j else anchors[:,None].expand(2,32)
            exact = z[:,None,j]+net.model.correction(net.embed(prev))
            want = exact.gather(-1,pool.tokens[:,j,None,:].expand(-1,32,-1))
            torch.testing.assert_close(pool.logits[:,j],want)
        altered = z.clone()
        altered[:,4:] += torch.randn_like(altered[:,4:])
        changed = compact_pool(net.markov_head,altered,anchors,32)
        for rule in ("base","greedy","marginal"):
            self.assertTrue(torch.equal(choose(pool,rule)[:,:4],choose(changed,rule)[:,:4]))

    def test_search(self):
        torch.manual_seed(42)
        for k in (16,64):
            for tied in (True,False):
                x = torch.randn(23,7,k,k)*int(not tied)
                p = x.log_softmax(-1)
                y = torch.randint(-1,k,(23,7))
                y[:4] = 0
                left = torch.arange(23,0,-1)
                got = wide_progress(p,y,left)
                if k==16:
                    self.assertTrue(torch.equal(got,progress(p,y,left)))
                elif tied:
                    self.assertEqual(got[:4].tolist(),[2]*4)
                self.assertTrue(((got<=8) & (got<=left) & (got>=1)).all())
        for k in (2,5):
            x = torch.randn(1,3,k,k).double().log_softmax(-1)
            paths = []
            for d in (1,2,3):
                for seq in product(range(k),repeat=d):
                    logp = sum(float(x[0,j,seq[j-1] if j else 0,t]) for j,t in enumerate(seq))
                    paths.append((logp,seq))
            best = [s for _,s in sorted(paths,reverse=True)[:9]]
            y = torch.tensor(list(product(range(k),repeat=3)))
            expected = [1+sum(tuple(row[:len(s)])==s for s in best) for row in y.tolist()]
            self.assertEqual(wide_progress(x.expand(len(y),-1,-1,-1),y,y.new_full((len(y),),4),9).tolist(),
                             expected)
