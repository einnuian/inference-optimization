"""Verify refill order, changing group widths, full request clocks and probe cutoffs."""
from copy import deepcopy
from itertools import count
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import torch

from test_golem_batch import setup as golem_setup
from test_packet_decode import system, Chain
from test_paired_decode import Script, output
from training.reuse.queue_decode import run, CHAIN, SERIAL
from training.reuse.queue_audit import reconstruct

FLEX = (48, 64, 16, 8)


class Flexible(Script):
    def __init__(self):
        super().__init__(31)

    def propose(self, tokens, pos):
        self.n = self.width-1
        block, used = super().propose(tokens, pos)
        # Supply the explicit ancestry for the 15-node chain as well.
        if self.n == 15:
            p = torch.arange(15)[None]
            self.refiner.tree = NS(depth=p+1, parent=p, visible=p[:,None,:]<=p[:,:,None])
        return block, used


def execute(mode, widths, *, limit=None, n=24, cap=44, eos=(32,), audit=False):
    engine, p = system()
    prompts = ([p[0], p[2], p[3], p[1]]*6)[:n]
    drafts = [dict(serial=None, chain=Chain(31), tree=Flexible())[mode] for _ in range(4)]
    row = run(engine,prompts,drafts,mode,widths,cap,set(eos),audit=audit,limit=limit,
              clock=count(1).__next__,sync=lambda:None)
    reconstruct(row,n,mode,widths,cap,set(eos),audit=audit,limit=limit)
    return row


class TestArrival(TestCase):
    def test_complete(self):
        for n in (1,4,8,12,24):
            for cap in (1,19,44):
                ref = execute("serial", SERIAL, n=n, cap=cap)
                for mode,w in (("chain",CHAIN),("tree",FLEX),("tree",CHAIN)):
                    row = execute(mode,w,n=n,cap=cap,audit=True)
                    self.assertEqual(row["ids"],ref["ids"])
                    if cap==1:
                        self.assertFalse(row["rounds"])
                    if cap==44 and n>4:
                        self.assertTrue(any(step>0 for step,_ in row["admitted"]))
                        self.assertTrue(all(a<b for a,b in zip(row["first"],row["first"][1:])))

    def test_grouped_refill_and_sparse_tail(self):
        net, drafts, group = golem_setup()
        engine, x = system()
        # Owner 1 gets a long prefix, an immediate EOS and a short prefix.
        prompts = [x[2], x[0].repeat(1, 12), x[3], x[2], x[1], x[0]]
        keys = []

        def target(ids):
            y = output(ids)
            y.hidden_states = net(ids).hidden_states
            return y

        def grouped(active):
            keys.append(tuple(q.owner for q in active))
            return group(active)

        def decode(batch):
            with patch("test_paired_decode.output", target):
                return run(engine, prompts, drafts, "tree", CHAIN, 12, {32}, group=batch,
                           audit=True, clock=count(1).__next__, sync=lambda: None)

        expected = decode(None)
        row = decode(grouped)
        reconstruct(row, len(prompts), "tree", CHAIN, 12, {32}, audit=True)
        self.assertEqual(row, expected)
        self.assertEqual(row["owners"], [0, 1, 2, 3, 1, 1])
        self.assertEqual(row["ids"][4], [32])
        self.assertIn((0, 2, 3), keys)
        self.assertEqual(list(map(len, keys)), [r[0] for r in row["rounds"]])

    def test_invalid_group(self):
        engine, prompts = system()
        drafts = [Script(31) for _ in range(4)]
        for mode, widths, states in (("serial", SERIAL, [None]*4), ("chain", CHAIN, drafts),
                                     ("tree", FLEX, drafts)):
            with self.assertRaisesRegex(ValueError, "Grouped"):
                run(engine, prompts, states, mode, widths, 1, {32}, group=lambda active: [])
        for group in (False, lambda active: [], lambda active: [None]*len(active)):
            with self.assertRaises(ValueError):
                run(engine, prompts, drafts, "tree", CHAIN, 12, {32}, group=group, sync=lambda: None)
        self.assertFalse(engine.widths)

    def test_truncation(self):
        for n in (1,2,3,4):
            row = execute("tree", FLEX, limit=2, n=n, eos=(63,))
            self.assertEqual([r[0] for r in row["rounds"]],[n,n])
            with self.assertRaises(ValueError):
                reconstruct(row,n,"tree",FLEX,44,{63})
        end = execute("tree", FLEX, limit=6, n=2)
        self.assertLess(len(end["rounds"]),6)

    def test_tamper(self):
        changes = [lambda r:r["owners"].__setitem__(2,0),
                   lambda r:r["rounds"][0].__setitem__(1,16),
                   lambda r:r["steps"][0][0].__setitem__(0,31),
                   lambda r:r["done"].__setitem__(0,0),
                   lambda r:r["first"].__setitem__(0,float("nan")),
                   lambda r:r["rounds"][1].__setitem__(3,0),
                   lambda r:r["admitted"][-1].__setitem__(0,0),
                   lambda r:r["ids"][1].__setitem__(0,32)]
        template = execute("tree", FLEX)
        for fn in changes:
            row = deepcopy(template)
            fn(row)
            with self.assertRaises(ValueError):
                reconstruct(row,24,"tree",FLEX,44,{32})

    def test_invalid(self):
        for mode, widths in (("tree",(8,16,24,32)),("tree",(8,16,48,32)),("serial",CHAIN)):
            with self.assertRaises(ValueError):
                execute(mode,widths)
        with self.assertRaisesRegex(ValueError,"prefill"):
            execute("tree",FLEX,n=4,limit=1)
