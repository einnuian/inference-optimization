import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from training.cluster import controller_horizon as h


class HorizonTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        (self.root/"queue").mkdir()
        self.states={"301":"live","302":"live"}
        self.state={"plan_sha256":"a"*64,"submissions":{
            "controller-1":{"job_id":"301","created":100.},"controller-2":{"job_id":"302"},
            "cpu-1":{"job_id":"401","name":"cpu-first","argv":["original"]}}}
        self.plan={"slots":[{"name":"short","original":"101"},{"name":"burst","original":"102"}]}
        self.ext={"base_sha256":"a"*64,"minimum_minutes":120,"expires":2000.,"max_starts":5}
        self.sha="e"*64
        self.calls=[]
        self.now=110.
        self.addCleanup(patch.stopall)
        patch.object(h.time,"time",lambda:self.now).start()
        patch.object(h.dispatch,"allocation_states",lambda ids:{k:self.states[k] for k in ids if k in self.states}).start()
        patch.object(h.dispatch,"command",self.issue).start()
        self.advance=patch.object(h.dispatch,"advance",return_value="waiting").start()

    def issue(self,*args):
        self.assertEqual(args[0],"sbatch")
        self.calls.append(args)
        return str(500+len(self.calls))

    def tick(self,index=0,job=None):
        return h.horizon_tick(self.root,self.root/"extension",self.ext,self.sha,self.plan,self.state,
                              lambda:None,index,job)

    def test_hands_off_old_sparse_chain_and_reuses_worker_ledger(self):
        self.assertEqual(self.tick(),"handoff")
        self.assertIn("--dependency=afterany:302",self.calls[0])
        self.assertIn("--time-min=120",self.calls[0])
        self.assertEqual(self.tick(),"armed")
        self.assertEqual(len(self.calls),1)
        self.states.update({"302":"terminal","303":"live"})
        self.state["submissions"]["controller-3"]={"job_id":"303"}
        self.assertEqual(self.tick(1,"501"),"handoff")
        self.assertIn("--dependency=afterany:303",self.calls[1])
        self.advance.assert_not_called()
        self.states["303"]="terminal"
        self.assertEqual(self.tick(2,"502"),"waiting")
        self.assertIn("--dependency=afterany:502",self.calls[2])
        self.assertEqual(self.tick(2,"502"),"waiting")
        self.assertEqual(len(self.calls),3)
        args=self.advance.call_args.args
        self.assertIs(args[1],self.plan)
        self.assertEqual(args[2],"a"*64)
        self.assertIs(args[3],self.state)
        self.assertEqual(self.state["submissions"]["cpu-1"]["job_id"],"401")

    def test_deadline_stops_active_and_late_queued_controllers(self):
        self.tick()
        self.now=2000.
        self.assertEqual(self.tick(1,"501"),"closed")
        self.assertEqual(len(self.calls),1)
        self.advance.assert_not_called()
        self.now=2200.
        self.assertEqual(self.tick(),"closed")

    def test_ambiguous_scheduler_state_and_unregistered_jobs_fail_closed(self):
        self.states.pop("302")
        self.assertEqual(self.tick(),"unconfirmed")
        self.assertFalse(self.calls)
        self.states["302"]="terminal"
        self.assertEqual(self.tick(),"armed")
        self.assertFalse(any("--dependency" in s for s in self.calls[0]))
        with self.assertRaisesRegex(ValueError,"unregistered"):
            self.tick(1,"999")
        self.ext["max_starts"]=1
        self.assertEqual(self.tick(1,"501"),"waiting")
        self.assertEqual(len(self.calls),1)
        self.sha="f"*64
        with self.assertRaisesRegex(ValueError,"does not own"):
            self.tick()

    def test_external_source_and_original_control_hashes(self):
        source=self.root/"source-releases"/("b"*40)
        cluster=source/"training/cluster"
        cluster.mkdir(parents=True)
        py=cluster/"controller_horizon.py"
        batch=cluster/"controller_horizon.sbatch"
        py.write_text("Python fixture")
        batch.write_text("batch fixture")
        actual={Path(m.__file__).name:h.digest(Path(m.__file__)) for m in (h.dispatch,h.dispatch.gates,h.dispatch.job_worker)}
        extension={"root":str(self.root),"source":str(source),"base_plan":"plan","base_sha256":"a"*64,
                   "extension_sha256":{p.name:h.digest(p) for p in (py,batch)}}
        with patch.multiple(h,SOURCE=source,HERE=py,BATCH=batch),patch.object(h.dispatch,"checked_plan",
                return_value={"control_sha256":actual}):
            self.assertIn("control_sha256",h.verified(self.root,extension))
            actual["dispatch_queue.py"]="b"*64
            with self.assertRaisesRegex(ValueError,"differs from the original"):
                h.verified(self.root,extension)
            batch.write_text("changed")
            with self.assertRaisesRegex(ValueError,"extension changed"):
                h.verified(self.root,extension)
