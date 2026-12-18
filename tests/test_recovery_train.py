"""Check the fixed study order, resume identity and exported parameters."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from test_recovery_loss import packet
from training.candidate_retention import sha_file, write_json
from training.reuse.artifacts import digest
from training.reuse.recovery_loss import ARMS, prepare
from training.reuse.recovery_train import (BATCH, CAPTURES, FIXED, GRIDS, MIX, NODES,
    PLAN, RATE, SLOTS, SOURCE, STEPS, TRAIN, audit, design, export, restore, save_resume,
    schedule, students, update)


class TestRecoveryTrain(TestCase):
    def test_check_schedule(self):
        self.assertEqual(TRAIN,BATCH*STEPS)
        refs = {i:(dict(i=i,split="train",length=2,sha=str(i)),dict(split="train"))
                for i in range(TRAIN)}
        rows = [dict(i=i,events=[[1,"terminal"]],source=str(i)) for i in refs]
        sig = dict(release=SOURCE,checkpoint=FIXED[4608],captures=CAPTURES,plan=PLAN,
                   grids=GRIDS,nodes=NODES,mix=MIX,rate=RATE,slots=SLOTS,rows=digest(rows))
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"schedule.json"
            write_json(p,dict(rows=rows,signature=sig))
            with patch("training.reuse.recovery_train.SCHEDULE",sha_file(p)):
                self.assertEqual(schedule(p,refs),rows)
                for k,v in (("split","validation"),("length",4),("sha","xxx"),("i",3)):
                    invalid = deepcopy(refs)
                    invalid[12][0][k] = v
                    with self.assertRaises(ValueError):
                        schedule(p,invalid)
                p.write_text("{}")
                with self.assertRaises(ValueError):
                    schedule(p,refs)

    def test_starting_point_and_optimizer(self):
        spec,order = design("test","cpu")
        self.assertEqual(sorted(order),list(range(TRAIN)))
        self.assertEqual(len(set(order)),TRAIN)
        rows = [dict(events=[None]*6)]*TRAIN
        m,r,x,y,plan,_ = packet()
        f = prepare(r,m,4,x,y,plan)
        arms,opts = students(m,"cpu")
        rec = dict(step=1,indices=order[:BATCH],job="trial",**update(arms,opts,r,[f]*BATCH,measure=True))
        audit([rec],order,rows)
        for k,v in (("step",0),("indices",order[BATCH:2*BATCH]),("anchors",17),
                    ("teacher_changes",49),("norms",{})):
            with self.assertRaises(ValueError):
                audit([dict(rec,**{k:v})],order,rows)
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            save_resume(p,arms,opts,spec,[rec])
            a,b = students(m,"cpu")
            with self.assertRaises(ValueError):
                restore(p,a,b,dict(spec,gpu="L40"))
            self.assertEqual(restore(p,a,b,spec),[rec])
            update(a,b,r,[f]*BATCH)
            update(arms,opts,r,[f]*BATCH)
            files = export(p,a,spec)
            for key in ARMS:
                path = p/(key+".pt")
                self.assertEqual(files[key],sha_file(path))
                data = torch.load(path,map_location="cpu",weights_only=True)
                self.assertEqual(data["signature"],spec)
                for name,t in arms[key].state_dict().items():
                    self.assertTrue(torch.equal(data["model"][name],t))
            (p/"resume.pt").write_bytes(b"error")
            with self.assertRaises(ValueError):
                restore(p,a,b,spec)
