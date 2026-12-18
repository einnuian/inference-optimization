"""Check causal indexing, mass conservation, placebo and gradients against a dense loss."""
from copy import deepcopy
from unittest import TestCase

import torch

from test_committed_grid import toy
from training.reuse.recovery_value import Event
from training.reuse.recovery_loss import ARMS, assign, backward, prepare, score
from training.reuse.supervision import loss_and_stats

EVENTS = [Event(1,"absent"),Event(5,"terminal"),Event(1,"pruned"),
          Event(1,"absent"),Event(1,"pruned"),Event(1,"terminal")]


def packet():
    draft = toy()
    readout = draft.embed,draft.head
    for layer in readout:
        layer.requires_grad_(False)
    from types import SimpleNamespace as NS
    net = NS(embed=draft.embed,head=draft.head)
    model = draft.model.train().requires_grad_(True)
    answer = [18,7,6,5,2,4,3]
    states = torch.randn(4,4+len(answer)-1,16)
    plan,meta = assign(EVENTS,7)
    return model,net,states,answer,plan,meta


class TestReweighting(TestCase):
    def test_mass(self):
        plan,stats = assign(EVENTS,7)
        self.assertEqual(stats["negative"],1)
        self.assertEqual(stats["fallback"],0)
        self.assertGreater(stats["rotation_tv"],0.)
        for w in plan.values():
            self.assertAlmostEqual(w.sum().item(),1.,places=6)
            self.assertFalse((w[torch.arange(6)[:,None]+torch.arange(7)>=6]!=0).any())
        self.assertLess(plan["future"][0,0],plan["immediate"][0,0])
        self.assertTrue(torch.equal(plan["future"].sort(0).values,plan["rotated"].sort(0).values))
        plan,stats = assign([Event(1,"terminal")],7)
        self.assertEqual(stats["fallback"],1)
        self.assertTrue(all(torch.equal(x,plan["prefix"]) for x in plan.values()))
        with self.assertRaises(ValueError):
            assign([Event(2,"depth"),Event(1,"absent"),Event(1,"terminal")],7)

    def test_causal(self):
        model,net,x,y,plan,_ = packet()
        a = prepare(net,model,4,x,y,plan)
        for i in range(6):
            omitted = x.clone()
            omitted[:,4+i:] += 10
            b = prepare(net,model,4,omitted,y[:i+1]+[13]*(6-i),plan)
            def predict(f):
                return model(model.memory(f.history),f.anchors,f.input_embedding)
            torch.testing.assert_close(predict(a)[:i+1],predict(b)[:i+1],atol=0,rtol=0)
            self.assertTrue(torch.equal(a.hidden[i],x[-1,4+i]))
            self.assertEqual(a.target[i],y[i+1])
        plan["prefix"][5,1] = .1
        with self.assertRaises(ValueError):
            prepare(net,model,4,x,y,plan)

    def test_dense_reference(self):
        model,net,x,y,plan,_ = packet()
        frame = prepare(net,model,4,x,y,plan)
        g = frame.index
        for arm in ARMS:
            dense = deepcopy(model)
            pred = dense(dense.memory(frame.history),frame.anchors,frame.input_embedding)
            logits = net.head(pred)+dense.correction_for(frame.input_embedding[g],pred)
            loss = (score(pred,logits,frame.hidden[g],frame.teacher[g],frame.target[g])*plan[arm]).sum()
            if arm=="prefix":
                valid = torch.arange(6)[:,None]+torch.arange(7)<6
                base,_ = loss_and_stats(pred,logits,frame.hidden[g],frame.teacher[g],
                                         frame.teacher[g].argmax(-1),valid)
                aligned = score(pred,logits,frame.hidden[g],frame.teacher[g],frame.teacher[g].argmax(-1))
                torch.testing.assert_close((aligned*plan[arm]).sum(),base)
            (loss/8).backward()
            for chunk in (1,4,9):
                small = deepcopy(model)
                result = backward(small,net,frame,arm,8,chunk)
                torch.testing.assert_close(loss,result)
                for p,q in zip(dense.parameters(),small.parameters(),strict=True):
                    torch.testing.assert_close(p.grad,q.grad)
                self.assertIsNone(net.head.weight.grad)
                self.assertIsNone(net.embed.weight.grad)
