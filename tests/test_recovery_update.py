"""Check that one pass preserves controls and uses distinct optimizer histories."""
from itertools import combinations
from unittest import TestCase

import torch
from test_recovery_loss import packet as inputs, EVENTS
from training.reuse.recovery_update import ARMS, BATCH, packet, students, update


class TestRecoveryUpdate(TestCase):
    def prepare(self):
        m,r,x,y,_,stats = inputs()
        record = dict(stats=stats,events=[[e.step,e.kind] for e in EVENTS])
        f = packet(r,m,(4,x,y),record)
        return m,r,f

    def test_update(self):
        m,r,f = self.prepare()
        arms,opts = students(m,"cpu")
        for key in ARMS:
            for p,q in zip(m.parameters(),arms[key].parameters(),strict=True):
                self.assertTrue(torch.equal(p,q))
                self.assertNotEqual(p.data_ptr(),q.data_ptr())
        result = update(arms,opts,r,(f for _ in range(BATCH)))
        self.assertEqual(result["anchors"],BATCH*len(EVENTS))
        self.assertEqual(result["teacher_changes"],BATCH*f.changes)
        self.assertEqual(len(set(result["losses"].values())),4)
        for a,b in combinations(ARMS,2):
            self.assertTrue(any(not torch.equal(p,q) for p,q in
                                zip(arms[a].parameters(),arms[b].parameters(),strict=True)))
        for arm in ARMS:
            self.assertEqual({float(s["step"]) for s in opts[arm].state.values()},{1.})
        self.assertTrue(all(p.grad is None for p in m.parameters()))
        self.assertIsNone(r.head.weight.grad)
        self.assertIsNone(r.embed.weight.grad)

    def test_wrong_inputs(self):
        m,r,f = self.prepare()
        arms,opts = students(m,"cpu")
        for n in (0,1,BATCH+1):
            with self.assertRaises(ValueError):
                update(arms,opts,r,[f]*n)
        self.assertTrue(all(not x.state for x in opts.values()))
        f.target[1] = 3
        f.teacher[2,1] = torch.nan
        with self.assertRaises(FloatingPointError):
            update(arms,opts,r,[f]*BATCH)
        self.assertTrue(all(not x.state for x in opts.values()))
