from collections import Counter
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from training.cluster import completion_controller as c


class CompletionTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name).resolve()
        self.q=self.root/"queue"
        self.q.mkdir()
        self.state={"plan_sha256":"b"*64,"submissions":{},"controller_horizon_sha256":"c"*64}
        self.plan={"slots":[dict(name=n,lane=lane,original=j,replacements=64,partition=p,qos=p) for n,lane,j,p in
                    (("short","gpu","101","short"),("burst","gpu","102","burst"),("cpu","cpu",None,"burst"))],
                   "terminal_units":["finish"],"control_sha256":{"job_worker.py":"w","queue_dependencies.py":"q"}}
        self.policy={"base_sha256":"b"*64,"legacy_sha256":"c"*64}
        self.sha="a"*64
        self.path=self.root/"policy.json"

    def test_adoption_rejects_live_or_unconfirmed_old_controller(self):
        self.state["submissions"]={"wall-horizon-1":{"job_id":"105"}}
        for states in ({},{"105":"live"}):
            with patch.object(c.d,"allocation_states",return_value=states), self.assertRaises(ValueError):
                c.quiescent(self.state,self.policy)
        with patch.object(c.d,"allocation_states",return_value={"105":"terminal"}),patch.object(c.d,"command",return_value="hph-cccccccccccc-2"),self.assertRaises(ValueError):
            c.quiescent(self.state,self.policy)

    def test_migration_preserves_live_workers_and_registers_before_release(self):
        self.state["submissions"].update({"wall-horizon-1":{"job_id":"103"},"short-1":{"job_id":"105"},"burst-1":{"job_id":"106"}})
        with c.d.ledger(self.root,self.policy["base_sha256"]) as (state,persist):
            state.update(self.state)
            persist()
        calls=[]
        def scheduler(*cmd):
            calls.append(cmd)
            if cmd[0]=="sbatch":
                return str(300+sum(v[0]=="sbatch" for v in calls))
            if cmd[0]=="scontrol":
                live=json.loads((self.q/".continuation/ledger.json").read_bytes())
                self.assertEqual(live["submissions"][c.KEY+"-1"]["job_id"],"301")
                self.assertEqual(live["submissions"][c.KEY+"-2"]["job_id"],"302")
                return ""
            if cmd[0]=="squeue":
                return "PENDING|JobHeldUser" if "-j" in cmd else ""
            self.fail(cmd)
        with patch.object(c.d,"allocation_states",return_value={"103":"terminal"}),patch.object(c.d,"command",scheduler):
            c.adopt(self.root,self.path,self.policy,self.sha)
            c.adopt(self.root,self.path,self.policy,self.sha)
        submits=[v for v in calls if v[0]=="sbatch"]
        self.assertEqual(len(submits),2)
        self.assertIn("--hold",submits[0])
        self.assertIn("--dependency=afterany:301",submits[1])
        self.assertEqual(self.state["submissions"]["short-1"]["job_id"],"105")
        self.assertEqual(self.state["submissions"]["burst-1"]["job_id"],"106")

    def test_past_original_cap_actual_demand_uses_one_hour_floor_and_larger_measured_floor(self):
        for i in range(1,65):
            self.state["submissions"][f"short-{i}"]={"job_id":str(500+i),"name":"x","argv":[]}
        for seconds,floor,expect in ((0,60,60),(6*3600,60,370),(0,720,720),(6*3600,720,720)):
            jobs=[]
            def submit(state,persist,key,name,args):
                if key in state["submissions"]:
                    return state["submissions"][key]["job_id"]
                jobs.append((key,args))
                return "800"
            with patch.object(c.d,"allocation_states",return_value={"564":"terminal","102":"live"}),patch.object(c.d,"submit_once",submit),patch.object(c.d,"demand",return_value=(Counter(gpu=2),{"gpu":set(),"cpu":set()},Counter(gpu=seconds))):
                c.d.advance(self.root,self.plan,self.sha,self.state,lambda:None,completion_guard=lambda *a:None,gpu_minimum_minutes=floor)
            self.assertEqual([k for k,_ in jobs],["short-65"])
            self.assertIn(f"--time-min={expect}",jobs[0][1])

    def test_missing_scheduler_evidence_stops_without_submitting_duplicate_workers(self):
        for absent in (True,False):
            health={}
            job="101"
            states={} if absent else {job:"terminal"}
            for count in range(1,4):
                with patch.object(c,"job_outcome",return_value=(None,None)):
                    guard=c.make_guard(self.root,health,lambda:None)
                    outcome=guard(self.plan["slots"][:1],{"short":job},states,Counter(gpu=1),{"gpu":set()})
                self.assertEqual(outcome,"accounting_pending" if count<3 else "needs_attention")
                health=json.loads(json.dumps(health))
            self.assertEqual(health["failure"]["job_ids"],[job])

    def test_scheduler_recovery_resets_consecutive_missing_polls(self):
        health={}
        guard=c.make_guard(self.root,health,lambda:None)
        def poll(states):
            return guard(self.plan["slots"][:1],{"short":"101"},states,Counter(gpu=1),{"gpu":set()})
        self.assertEqual(poll({}),"accounting_pending")
        self.assertIsNone(poll({"101":"live"}))
        self.assertEqual(poll({}),"accounting_pending")
        self.assertEqual(health["unknown_worker_polls"],{"101":1})

    def test_healthy_interrupted_units_can_span_unlimited_allocations(self):
        health={}
        guard=c.make_guard(self.root,health,lambda:None)
        slot=self.plan["slots"][0]
        with patch.object(c,"job_outcome",return_value=("FAILED","75:0")),patch.object(c,"worker_started",return_value=True):
            for j in range(80):
                job=str(1000+j)
                self.assertIsNone(guard([slot],{"short":job},{job:"terminal"},Counter(gpu=1),{"gpu":set()}))
                health=json.loads(json.dumps(health))
                guard=c.make_guard(self.root,health,lambda:None)
                self.assertEqual(health["short"]["failures"],0)

    def test_three_genuine_bootstrap_faults_stop_replacement_churn(self):
        health={}
        guard=c.make_guard(self.root,health,lambda:None)
        with patch.object(c,"job_outcome",return_value=("FAILED","1:0")),patch.object(c,"worker_started",return_value=False):
            for i in range(1,4):
                job=str(i)
                value=guard(self.plan["slots"][:1],{"short":job},{job:"terminal"},Counter(gpu=1),{"gpu":set()})
                self.assertEqual(value,"needs_attention" if i==3 else None)
                self.assertEqual(health["short"]["failures"],i)

    def test_blocked_or_failed_terminal_graph_never_reports_success(self):
        gate=c.make_guard(self.root,{},lambda:None)
        (self.q/"blocked.ready.json").write_text("{}")
        for i in range(3):
            self.assertEqual(gate([],{}, {},Counter(),{}),"needs_attention" if i==2 else None)
        (self.q/"blocked.ready.json").unlink()
        self.assertEqual(gate([],{}, {},Counter(),{}),"drained")
        self.assertEqual(c.terminal_summary(self.root,self.plan)["missing_terminal"],["finish"])
        unit={"id":"finish","review_status":"passed","reviewer":"gpt-6.2-astra"}
        (self.q/"finish.finished.json").write_text(json.dumps(unit))
        for state,code,want in (("failed",1,"needs_attention"),("blocked",1,"needs_attention"),("complete",0,"complete")):
            (self.q/"finish.result.json").write_text(json.dumps({"id":"finish","request":unit,"request_sha256":c.d.gates.request_digest(unit),"state":state,"exit_code":code}))
            self.assertEqual(c.terminal_summary(self.root,self.plan)["state"],want)

    def test_terminal_evidence_checks_output_bytes_and_invalid_descriptor(self):
        unit={"id":"finish","review_status":"passed","reviewer":"gpt-6.2-astra","produces":[{"path":"answer.json"}]}
        (self.root/"answer.json").write_text("{}")
        evidence=c.d.gates.file_evidence(self.root,unit["produces"],must_exist=True,capture=True)
        (self.q/"finish.finished.json").write_text(json.dumps(unit))
        rec={"id":"finish","request":unit,"request_sha256":c.d.gates.request_digest(unit),
             "state":"complete","exit_code":0,"outputs":evidence}
        (self.q/"finish.result.json").write_text(json.dumps(rec))
        self.assertEqual(c.terminal_summary(self.root,self.plan)["state"],"complete")
        (self.root/"answer.json").write_text("changed")
        (self.q/"corrupt.finished.json").write_text("invalid")
        self.assertEqual(c.terminal_summary(self.root,self.plan)["failed_or_unverified"],["corrupt","finish"])

    def test_existing_terminal_status_does_not_arm_another_controller(self):
        with c.d.ledger(self.root,self.policy["base_sha256"]) as (state,persist):
            state.update(completion_controller_sha256=self.sha,completion_status={"state":"complete"})
            state["submissions"][c.KEY+"-3"]={"job_id":"501"}
            persist()
        with patch.object(c,"register",side_effect=AssertionError),self.assertRaisesRegex(ValueError,"Unregistered"):
            c.tick(self.root,self.path,self.policy,self.sha,self.plan,3,"502")
        with patch.object(c,"register",side_effect=AssertionError):
            self.assertEqual(c.tick(self.root,self.path,self.policy,self.sha,self.plan,3,"501"),"complete")

    def pool_fixture(self):
        old = "d" * 64
        pool = dict(short="105", burst="106", short2="101", burst2="108")
        policy = {**self.policy, "previous_policy_sha256": old, "gpu_pool": pool, "gpu_minimum_minutes": 720}
        plan = c.expand_pool(self.plan, policy)
        with c.d.ledger(self.root,self.policy["base_sha256"]) as (state,persist):
            state.update(completion_controller_sha256=old,completion_health={"short": {"failures": 0}})
            state["submissions"].update({"short-1": {"job_id":"105","argv":[],"name":"s"},
                                         "burst-1": {"job_id":"106","argv":[],"name":"b"},
                                         c.KEY+"-1": {"job_id":"201","argv":[],"name":"old"}})
            persist()
        return policy, plan

    def test_four_slot_policy_handoff_is_idempotent_and_preserves_workers(self):
        policy, plan = self.pool_fixture()
        ledger=self.q/".continuation/ledger.json"
        original=json.loads(ledger.read_bytes())
        calls=[]
        def scheduler(*cmd):
            calls.append(cmd)
            if cmd[0]=="squeue":
                if "%i|%P" in cmd:
                    return "105|short\n106|burst\n101|short\n108|burst"
                return "301|PENDING|JobHeldUser" if not any(x[0]=="scontrol" for x in calls) else ""
            if cmd[0]=="sbatch":
                self.assertEqual(json.loads(ledger.read_bytes())["completion_controller_sha256"],
                                 policy["previous_policy_sha256"])
                return str(300+sum(x[0]=="sbatch" for x in calls))
            if cmd[0]=="scontrol":
                self.assertEqual(cmd,("scontrol","release","301"))
                registered=json.loads(ledger.read_bytes())
                self.assertEqual(registered["completion_controller_sha256"], self.sha)
                self.assertEqual(registered["submissions"][c.controller_prefix(policy,self.sha)+"-2"]["job_id"],"302")
                return ""
            self.fail(cmd)
        with patch.object(c.d,"command",scheduler):
            for _ in range(2):
                c.adopt(self.root,self.path,policy,self.sha,plan)
        saved=json.loads(ledger.read_bytes())
        for key,record in original["submissions"].items():
            self.assertEqual(saved["submissions"][key],record)
        self.assertEqual(saved["completion_health"],original["completion_health"])
        self.assertEqual(sum(x[0]=="sbatch" for x in calls),2)
        self.assertEqual(sum(x[0]=="scontrol" for x in calls),1)

    def test_four_slot_renewal_checks_predecessor_and_preserves_worker_records(self):
        old, _ = self.pool_fixture()
        previous = self.root / "four-workers.json"
        previous.write_text(json.dumps(old))
        previous_sha = c.digest(previous)
        jobs = dict(short="105", burst="106", short2="151", burst2="108")
        policy = dict(old, previous_policy_sha256=previous_sha, gpu_pool=jobs, gpu_minimum_minutes=60)
        plan = c.expand_pool(self.plan, policy)
        with c.d.ledger(self.root, self.policy["base_sha256"]) as (state, persist):
            state["completion_controller_sha256"] = previous_sha
            records = state["submissions"]
            records[c.controller_prefix(old, previous_sha) + "-1"] = {
                "job_id": "202", "argv": [str(previous), previous_sha, "1"]}
            records["short2-1"] = {"job_id": "151", "argv": [], "name": "s2"}
            before = dict(records)
            persist()
        submissions = []
        def scheduler(*cmd):
            if cmd[0] == "squeue":
                if "%i|%P" in cmd:
                    return "105|short\n106|burst\n151|short\n108|burst"
                return ""
            self.assertEqual(cmd[0], "sbatch")
            self.assertIn(str(c.BATCH), cmd)
            submissions.append(cmd)
            return str(300 + len(submissions))
        with patch.object(c.d, "command", scheduler):
            for slot in ("short2", "burst2"):
                changed = dict(policy, gpu_pool={**jobs, slot: "999"})
                with self.assertRaisesRegex(ValueError, f"{slot} worker changed"):
                    c.adopt(self.root, self.path, changed, self.sha, c.expand_pool(self.plan, changed))
            self.assertEqual(submissions, [])
            for _ in range(2):
                c.adopt(self.root, self.path, policy, self.sha, plan)
        saved = json.loads((self.q/".continuation/ledger.json").read_bytes())
        self.assertEqual(saved["completion_controller_sha256"], self.sha)
        self.assertEqual({key: saved["submissions"][key] for key in before}, before)
        self.assertEqual(len(submissions), 2)

    def test_expansion_rejects_wrong_owner_duplicate_and_changed_worker_before_submission(self):
        policy,plan=self.pool_fixture()
        with self.assertRaises(ValueError):
            c.expand_pool(self.plan,{**policy,"gpu_pool":{**policy["gpu_pool"],"burst2":"105"}})
        with patch.object(c.d,"command",return_value="105|short\n106|burst\n101|short\n108|short"), patch.object(c,"register") as register:
            for candidate in (dict(policy,previous_policy_sha256="f"*64), policy,
                              dict(policy,gpu_pool={**policy["gpu_pool"],"short":"109"})):
                with self.assertRaises(ValueError):
                    c.adopt(self.root,self.path,candidate,self.sha,plan)
            register.assert_not_called()

    def test_uncertain_successor_preserves_prior_owner_and_does_not_release(self):
        policy,plan=self.pool_fixture()
        def scheduler(*cmd):
            if cmd[0]=="squeue":
                return "105|short\n106|burst\n101|short\n108|burst"
            if cmd[0]=="sbatch" and "--hold" in cmd:
                return "301"
            if cmd[0]=="sbatch":
                raise RuntimeError("scheduler response unavailable")
            self.fail(cmd)
        with patch.object(c.d,"command",scheduler), self.assertRaises(RuntimeError):
            c.adopt(self.root,self.path,policy,self.sha,plan)
        state=json.loads((self.q/".continuation/ledger.json").read_bytes())
        self.assertEqual(state["completion_controller_sha256"],policy["previous_policy_sha256"])

    def test_four_runnable_units_renew_two_short_two_burst_at_one_hour(self):
        policy,plan=self.pool_fixture()
        with c.d.ledger(self.root,self.policy["base_sha256"]) as (state,persist):
            for i in range(5):
                (self.q/f"u{i}.ready.json").write_text(json.dumps({"id":f"u{i}","lane":"gpu","min_remaining_seconds":21600}))
            self.assertEqual(c.d.demand(self.q)[0]["gpu"],2)
            self.assertEqual(c.d.demand(self.q,4)[0]["gpu"],4)
            def scheduler(*cmd):
                self.assertEqual(cmd[0],"sbatch")
                return "8" + str(len(state["submissions"]))
            with patch.object(c.d,"command",scheduler),patch.object(c.d,"allocation_states",
                        return_value={job:"terminal" for job in policy["gpu_pool"].values()}):
                c.d.advance(self.root,plan,self.sha,state,persist,completion_guard=lambda *a:None,gpu_minimum_minutes=60,fixed_gpu_minimum=True)
            for slot,key in (("short","short-2"),("short","short2-1"),("burst","burst-2"),("burst","burst2-1")):
                argv=state["submissions"][key]["argv"]
                self.assertIn("--time-min=60",argv)
                self.assertIn("--partition="+slot,argv)
                self.assertIn("--qos="+("h012" if slot=="short" else "burst"),argv)
