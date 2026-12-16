"""Inspect the training weights and check that update probes leave AdamW unchanged."""
from unittest import TestCase

import torch

from test_recovery_loss import EVENTS, packet
from training.reuse.recovery_diagnostics import concentration
from training.reuse.recovery_loss import ARMS, prepare
from training.reuse.recovery_update import BATCH, students, update


class TestDiagnostics(TestCase):
    def test_measurement_does_not_change_updates(self):
        m,r,x,y,plan,_ = packet()
        f = prepare(r,m,4,x,y,plan)
        control,co = students(m,"cpu")
        a,ao = students(m,"cpu")
        update(control,co,r,[f]*BATCH)
        row = update(a,ao,r,[f]*BATCH,measure=True)
        for k in ARMS:
            delta = []
            for p,q,base in zip(control[k].parameters(),a[k].parameters(),m.parameters(),strict=True):
                self.assertTrue(torch.equal(p,q))
                delta.append((p-base).flatten())
            actual = torch.linalg.vector_norm(torch.cat(delta)).item()
            self.assertAlmostEqual(actual,row["change"]["norm"][k],places=6)
            self.assertGreater(row["clip"][k],0.)
            self.assertLessEqual(row["clip"][k],1.)
        for key in ("gradient","change"):
            self.assertEqual(len(row[key]["cosine"]),6)
            self.assertTrue(all(abs(z)<=1.00001 for z in row[key]["cosine"].values()))

    def test_mass(self):
        data = [dict(i=1,events=[[e.step,e.kind] for e in EVENTS]),dict(i=2,events=[[1,"terminal"]])]
        a,b = concentration(data,7)
        self.assertEqual(a["eligible"],4)
        self.assertGreater(a["changed"],0)
        self.assertGreater(a["positive_mass"],0)
        self.assertEqual(a["negative"],1)
        self.assertEqual(b["eligible"],0)
        self.assertEqual(b["fallback"],1)
        self.assertEqual(b["weights"]["future"],dict(maximum=1.,effective=1.))
