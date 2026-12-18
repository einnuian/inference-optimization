"""Qualify Compact GPU policy wiring and the blocked graph microbenchmark."""
from collections import Counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
from torch import nn

from training.reuse import pool_gpu as g
from training.reuse.compact import Compact, Config
from training.reuse.committed_grid import FrozenReadout
from training.reuse.mtp_tree import MarkovTree
from training.reuse.verified_arms import names
from training.reuse.verified_panel import plan


def small():
    torch.manual_seed(100)
    c = Config(target=16,vocab=80,width=16,ffn=24,heads=2,window=4,rank=4)
    net = FrozenReadout.__new__(FrozenReadout)
    net.embed = nn.Embedding(c.vocab,c.target)
    net.head = nn.Linear(c.target,c.vocab,bias=False)
    return Compact(c).eval(),net


def records():
    return [dict(prefix=i,block=b,method=k,us=30.,replays=g.REPLAYS)
            for i in (0,1) for b in range(g.BLOCKS) for k in g.order(i,b)]


class TestPoolGPU(TestCase):
    def test_design_and_balanced_order(self):
        arms = names("pool31")
        self.assertEqual(len(arms),9)
        self.assertEqual(arms[0],"target/serial")
        self.assertEqual(arms[1:], [g.KEY+"/"+k for k in g.METHODS])
        self.assertEqual(g.PRIMARY,("recursive","marginal_mass"))
        self.assertTrue(all(k.endswith("-flex-shared") for k in arms[1:]))
        for i in range(2):
            for j in range(8):
                pos = Counter(g.order(i,b)[j] for b in range(g.BLOCKS))
                self.assertEqual(pos,dict.fromkeys(g.METHODS,2))
        g.validate(records())
        for bad in (records()[1:],records()[::-1],records()[:-1]+[dict(records()[-1],us=float("nan"))]):
            with self.assertRaises(ValueError):
                g.validate(bad)
        with self.assertRaises(ValueError):
            plan(None,"pool31",30)
        fake = dict(inputs=[[10]*315]*24, warm=[[10]*72]*2, cap=128, paths={"dspine":"test"})
        with patch("training.reuse.verified_panel.requests",return_value=fake), \
             patch("training.reuse.verified_panel.students",return_value=({g.KEY:"sha"},{})):
            row = plan(SimpleNamespace(root=None,study=None),"pool31",24)
            self.assertEqual(row["arms"],arms)
            self.assertNotIn("dspine",row["paths"])

    @torch.inference_mode()
    def test_compare_all_graphs(self):
        model,teacher = small()
        drafts = g.drafts(model,teacher,capture=False)
        x = torch.randn(3,4,16)
        ids = {}
        for name,draft in drafts.items():
            for dst,src in zip(draft.views,x):
                dst.copy_(src)
            draft.anchor.fill_(17)
            ids[name] = draft.forward()
            g.verify_choice(draft.refiner,ids[name])
        expected = g.eager(drafts)
        for key,draft in drafts.items():
            ref = draft.refiner
            g.compare_grid(ref,expected[g.METHODS[key]])
            with self.assertRaises(ValueError):
                g.compare_grid(ref,(ref.candidates+1,ref.logp))
            with self.assertRaises(ValueError):
                g.verify_choice(ref,ids[key]+1)
        a = drafts[g.BASELINE]
        head = a.markov_head
        logits = a.logits(a.model(model.memory(a.views),a.length,a.embed(a.anchor)))
        original = MarkovTree("best",31)
        self.assertTrue(torch.equal(ids[g.BASELINE],original.select(head,logits,a.anchor)))
        ref = a.refiner
        ref.logp = ref.logp-0.02
        with self.assertRaises(ValueError):
            g.verify_choice(ref,ids[g.BASELINE])
        with self.assertRaises(ValueError):
            g.ranked(head,logits,a.anchor,"other")
