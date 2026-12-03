from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from training.cluster import dispatch_queue as d
from training.cluster import queue_dependencies as gates


class DispatchTests(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)
        (self.root/"queue").mkdir()
        control=self.root/"control"
        control.mkdir()
        for name in d.CONTROL:
            (control/name).write_text(name)
        self.plan=self.root/"plan.json"
        self.commands=[]
        self.states={"101":"PENDING","102":"PENDING"}
        self.names={}
        self.issue=300
        self.sha=self.run_action("plan","--short-job","101","--burst-job","102","--gpu-replacements","1",
                                 "--cpu-replacements","1","--controller-windows","2","--cpu-partition","burst")

    def scheduler(self,*args):
        self.commands.append(args)
        if args[0]=="squeue":
            if "--name" in args:
                return self.names.get(args[args.index("--name")+1],"")
            return "\n".join(k+"|"+v for k,v in self.states.items() if v not in d.TERMINAL)
        if args[0]=="sacct":
            if "--name" in args:
                return ""
            return "\n".join(k+"|"+v for k,v in self.states.items())
        self.assertEqual(args[0],"sbatch")
        self.issue+=1
        job=str(self.issue)
        self.states[job]="PENDING"
        self.names[args[2].split("=",1)[1]]=job
        return job+";fixture"

    def run_action(self,action,*extra):
        argv=["dispatch",action,"--root",str(self.root),"--plan",str(self.plan),*extra]
        if action!="plan":
            argv+=["--plan-sha256",self.sha]
        out=io.StringIO()
        with patch.object(sys,"argv",argv),patch.object(d.signal,"signal"),patch.object(d,"command",self.scheduler),redirect_stdout(out):
            d.main()
        return out.getvalue().strip()

    def request(self,name,**fields):
        src=self.root/"task.py"
        src.write_text("pass")
        req={"id":name,"cwd":str(self.root),"argv":[sys.executable,str(src)],"review_status":"passed",
             "reviewer":"gpt-6.2-astra","source_hashes":{str(src):hashlib.sha256(src.read_bytes()).hexdigest()},**fields}
        (self.root/"queue"/(name+".ready.json")).write_text(json.dumps(req))
        return req

    def test_finite_controller_chain_and_existing_jobs_unchanged(self):
        self.run_action("arm");self.run_action("arm")
        submits=[c for c in self.commands if c[0]=="sbatch"]
        self.assertEqual(len(submits),2)
        self.assertIn("--dependency=afterany:301",submits[1])
        self.assertTrue(all("--partition=burst" in c and "--qos=burst" in c for c in submits))
        for name in ("a","b"):
            self.request(name)
        self.request("c",lane="cpu")
        self.run_action("tick");self.run_action("tick")
        self.assertEqual(self.issue,303)
        self.assertTrue(any(c[-1].endswith("cpu_worker.sbatch") for c in self.commands if c[0]=="sbatch"))
        self.states.update({"101":"TIMEOUT","102":"PREEMPTED"})
        self.run_action("tick");self.run_action("tick")
        self.assertEqual(self.issue,305)
        self.states.update({"304":"COMPLETED","305":"TIMEOUT","303":"COMPLETED"})
        self.run_action("tick")
        self.assertEqual(self.issue,305)
        self.assertTrue(all(c[0] in {"squeue","sacct","sbatch"} for c in self.commands))

    def test_no_allocation_for_failed_missing_or_storage_blocked_work(self):
        self.states={"101":"TIMEOUT","102":"COMPLETED"}
        self.request("waiting",requires_files=[{"path":"decision.json"}])
        self.request("large",min_free_bytes=10**22)
        parent=self.request("bad",requires_files=[{"path":"decision-present.json","fields":{"status":"pass"}}])
        self.request("child",requires_units=[{"id":"bad","request_sha256":gates.request_digest(parent)}])
        (self.root/"decision-present.json").write_text('{"status":"failed"}')
        self.run_action("tick");self.run_action("tick")
        self.assertEqual(self.issue,300)
        for name in ("bad","child"):
            result=json.loads((self.root/"queue"/(name+".result.json")).read_text())
            self.assertEqual(result["state"],"blocked")
        self.assertTrue((self.root/"queue/waiting.ready.json").exists())
        (self.root/"decision.json").write_text("{}")
        self.run_action("tick")
        self.assertEqual(self.issue,301)

    def test_uncertain_rpc_recovers_without_duplicate_submission(self):
        state={"submissions":{}}
        calls=[]
        def unsure(*args):
            self.scheduler(*args)
            calls.append(args)
            raise RuntimeError("Response lost")
        with patch.object(d,"command",unsure):
            self.assertIsNone(d.submit_once(state,lambda:None,"unique","test-hpml",["worker.sbatch"]))
        with patch.object(d,"command",self.scheduler):
            self.assertEqual(d.submit_once(state,lambda:None,"unique","test-hpml",["worker.sbatch"]),"301")
        self.assertEqual(len(calls),1)
        self.assertEqual(self.issue,301)

    def test_changed_worker_source_fails_before_submitting(self):
        (self.root/"control/job_worker.py").write_text("changed")
        with self.assertRaisesRegex(ValueError,"control source"):
            self.run_action("arm")
        self.assertEqual(self.issue,300)

    def test_measured_duration_sets_slurm_backfill_minimum(self):
        self.states={"101":"TIMEOUT","102":"COMPLETED"}
        (self.root/"timing").write_text('{"status":"passed","seconds":5}')
        self.request("long",min_remaining_seconds=3600,
                     walltime_estimates=[{"path":"timing","field":"seconds","multiplier":1024,"padding_seconds":600}])
        self.run_action("tick")
        submits=[c for c in self.commands if c[0]=="sbatch"]
        self.assertEqual(len(submits),1)
        self.assertIn("--time-min=106",submits[0])

    def test_sparse_horizon_extends_only_from_the_active_registered_controller(self):
        self.plan.unlink()
        self.sha=self.run_action("plan","--short-job","101","--burst-job","102","--gpu-replacements","1",
                                 "--cpu-replacements","1","--controller-windows","20","--cpu-partition","burst")
        self.run_action("arm")
        self.assertEqual(self.issue,302)
        with patch.dict(os.environ,{"SLURM_JOB_ID":"999"}),self.assertRaisesRegex(ValueError,"registered Slurm"):
            self.run_action("watch","--controller-index","2")
        with patch.dict(os.environ,{"SLURM_JOB_ID":"302"}),patch.object(d.time,"sleep",side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_action("watch","--controller-index","2")
        self.assertEqual(self.issue,303)
        self.assertTrue(any("--dependency=afterany:302" in c for c in self.commands))
