"""Check the shared 64-token shortlist using two independent draft architectures."""
from unittest import TestCase
from unittest.mock import patch
from pathlib import Path

import torch

from test_committed_grid import toy
from test_temperature import Target, Toy, bridge
from training.reuse.full_grid import D31, compact_grid, spine_grid
from training.reuse.graphdraft import GraphTree
from training.reuse import pool_math as m
from training.reuse.pool_transfer import (C_RULES,D_RULES,compare_compact,compare_spine,
                                          paths,spine_options,spine_pool)


def verify(test, data, n, rules):
    test.assertEqual(tuple(data["paths"]),rules)
    test.assertLessEqual(data["checks"]["starts"],n)
    for path in data["paths"].values():
        i = 0
        for j,delta,label in path:
            test.assertEqual(i,j)
            i += delta
            test.assertEqual(i==n,label=="end")
        test.assertEqual(i,n)


class PoolTransfer(TestCase):
    def test_reference_identity_and_order(self):
        indices = list(range(2,24,6))
        env = dict(protocol=m.PROTOCOL,study=m.FROZEN,compact=m.FIXED[4608],spine="sp",
                   torch=str(torch.__version__),cpu=torch.backends.cpu.get_cpu_capability(),
                   threads=16,release=m.MATH)
        examples = [([1,i],[2,i]) for i in range(24)]
        rows = [dict(index=i, environment=env, length=2, prompt=m.digest([1,i]),
                     answer=m.digest([2,i])) for i in indices]
        receipt = dict(indices=indices,sha256="fixture",environment=env)
        with patch.object(m,"sha_file",return_value=m.BASE[2]), \
             patch.object(m,"verified_part",return_value=(receipt,rows)):
            self.assertEqual(m.verified_rows(Path("g"),2,examples,"sp")[1],rows)
            with self.assertRaises(ValueError):
                m.verified_rows(Path("g"),1,examples,"sp")
            with self.assertRaises(ValueError):
                m.verified_rows(Path("g"),2,examples,"other")
            rows.reverse()
            with self.assertRaises(ValueError):
                m.verified_rows(Path("g"),2,examples,"sp")

    @torch.inference_mode()
    def test_spine_replay(self):
        torch.manual_seed(4)
        net = Target(Toy().eval())
        draft = GraphTree((net.model,bridge(net.model)),"dspine",D31,net,capacity=160)
        prompt, answer = list(range(24)), list(range(19))
        hidden = dict(enumerate(net(torch.tensor([prompt+answer[:-1]])).hidden_states))
        data = spine_grid(draft,hidden,prompt,answer)
        result = compare_spine(draft,hidden,prompt,answer,data,32)
        verify(self,result,len(answer)-1,D_RULES)
        self.assertEqual(result,compare_spine(draft,hidden,prompt,answer,data,32))
        original = draft.refiner
        data["candidates"][0,0,0] += 1
        with self.assertRaises(ArithmeticError):
            compare_spine(draft,hidden,prompt,answer,data,32)
        self.assertIs(draft.refiner,original)

    @torch.inference_mode()
    def test_matched_arithmetic(self):
        torch.manual_seed(53)
        b = bridge(Toy().eval())
        scores = torch.zeros(31,41)
        raw = torch.randn(32,16)
        stash = raw,raw.square().mean(-1).sqrt(),torch.randn(32,9)
        token = torch.zeros((1,32),dtype=torch.long)
        a = spine_pool(b,scores,stash,token,16)
        wide = spine_pool(b,scores,stash,token,32)
        explicit = spine_options((a.tokens,a.logits),wide)
        self.assertTrue(torch.equal(a.tokens,torch.arange(16).expand(1,31,16)))
        torch.testing.assert_close(explicit["base"][1],explicit["original"][1])
        self.assertTrue((explicit["base_mass"][1].exp().sum(-1) <= 1.00001).all())
        for name in ("base","marginal"):
            self.assertTrue(torch.equal(explicit[name][0],explicit[name+"_mass"][0]))
        with self.assertRaises(ValueError):
            spine_pool(b,scores,stash,token,64)

    @torch.inference_mode()
    def test_compact_replay(self):
        draft = toy()
        prompt,answer = [1,4,7],[4,6,3,9,8,11,12,7,2,3,1,36]
        hidden = {j+1:torch.randn(1,len(prompt)+len(answer)-1,16) for j in draft.model.c.taps}
        data = compact_grid(draft,hidden,prompt,answer)
        result = compare_compact(draft,hidden,prompt,answer,data,32)
        verify(self,result,len(answer)-1,C_RULES)
        with self.assertRaises(ValueError):
            paths(data,answer,C_RULES,lambda _: {})
        data["scores"][0,0,0,0] += 1
        with self.assertRaises(ArithmeticError):
            compare_compact(draft,hidden,prompt,answer,data,32)
