"""Reject an incompatible training job or altered optimizer diagnostics."""
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from training.candidate_retention import write_json
from training.reuse.recovery_export import (TRAINING, diagnostics, registered)
from training.reuse.recovery_train import ARMS, STEPS, TRAIN, design


class TestRecoveryExport(TestCase):
    def test_binding(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)/TRAINING/"cpu-12-0"
            run.mkdir(parents=True)
            spec,order = design(TRAINING,"cpu")
            a = dict(threads=16,hardware=dict(cpu="AVX512"),job="12",prior=None)
            r = dict(signature=spec,allocation=a)
            write_json(run/"start.json",r)
            receipt = dict(**r,start_step=0,files=dict.fromkeys(ARMS,"test"),log=[dict(job="12")]*STEPS)
            write_json(run/"complete.json",receipt)
            self.assertEqual(registered(run)[1],order)
            for k,v in (("start_step",1),("log",[]),("files",{}),
                        ("allocation",dict(a,job="13")),("signature",dict(spec,seed=0))):
                write_json(run/"complete.json",dict(receipt,**{k:v}))
                with self.assertRaises(ValueError):
                    registered(run)

    def test_gradient_checksum(self):
        w = dict.fromkeys(ARMS,dict(maximum=.01,effective=100.))
        stats = [dict(i=i,weights=w) for i in range(TRAIN)]
        rec = dict(norm=dict.fromkeys(ARMS,1.),cosine={a+"_"+b:.3 for a,b in combinations(ARMS,2)})
        history = [dict(step=n+1,norms=dict.fromkeys(ARMS,2.),clip=dict.fromkeys(ARMS,1/(2.+1e-6)),
                        gradient=rec,change=rec) for n in range(STEPS)]
        rows = diagnostics(history,stats)
        self.assertEqual(len(rows["directions"]),36)
        self.assertEqual([x["clipped"] for x in rows["concentration"]],[STEPS]*4)
        history[-1]["clip"]["rotated"] = .8
        with self.assertRaises(ValueError):
            diagnostics(history,stats)
