import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from training.candidate_retention import sha_file, write_json
from training.measure_reserve_candidates import selected_inputs, comparison_fields, bracket_identity
from training.regenerated_rows import RegeneratedRows
from training.select_reserve_checkpoint import checked_panel, decide, main, registry
from training.study_candidates import StudyCandidates
from training.train_reserve import atomic_checkpoint


class StudySelectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        self.val = self.run / "selection.jsonl"
        rev = "a"*40
        with self.val.open("w") as dst:
            for j in range(4):
                print(json.dumps({"id":str(j),"conversation_id":str(j),"source":"s","group_id":str(j),
                            "split":"validation_selection","target_revision":rev,"tokenizer_revision":rev,
                            "prompt_ids":[1],"completion_ids":[2,3],"assistant_loss_mask":[0,1,1]}),file=dst)
        fields = ("rows_sha256","temperature","seed","accumulation","lr","clip","weight_decay","validation_prompts",
                  "source_sha256","runtime","screened_export")
        self.sig = {k:1 for k in fields}
        self.sig.update(purpose="study",config={"mode":"recurrent"},row_milestone=[5,6,100],warmup_steps=1,validation_prompts=4,
                        runtime={"torch":"2.6.0+cu124","transformers":"4.57.6"},
                        joint_steps=2,decode="alternating",teacher_revision=rev,validation_sha256=sha_file(self.val),
                        max_new_tokens=32,warmup_input="teacher_forced",refresh_anchors=8)
        write_json(self.run/"run-signature.json",self.sig)
        self.weights = torch.nn.Linear(2,2)
        self.store = StudyCandidates(self.run,self.sig)

    def update(self, step, count):
        s = self.store
        crossed = s.crossing(count)
        before = s.data["supervised_rows"]
        if crossed:
            s.capture(step,before,self.weights,atomic_checkpoint)
        with torch.no_grad():
            self.weights.weight.add_(1)
        if crossed or step >= self.sig["warmup_steps"]:
            s.capture(step+1,before+count,self.weights,atomic_checkpoint)
        s.advance(step,count,crossed)

    def make_candidates(self):
        for i,n in enumerate((3,4,2)):
            self.update(i,n)
        self.store.publish(3,3)
        return registry(self.run)[1]

    def test_registry_requires_each_protocols_registered_joint_steps(self):
        cases = (
            ("original", {"warmup_steps": 36, "joint_steps": 36}, (37, 72)),
            ("fresh", {"curriculum": "mixed_a", "warmup_steps": 0, "joint_steps": 64,
                       "checkpoint_step": [32, 64]}, (32, 64)),
            ("recovery", {"curriculum": "legacy", "continuation": {"parent_global_steps": 72},
                          "warmup_steps": 0, "joint_steps": 64, "checkpoint_step": [16, 32, 64]}, (16, 32, 64)),
        )
        for name, schedule, steps in cases:
            with self.subTest(name=name):
                run = self.run / name
                run.mkdir()
                signature = {**self.sig, **schedule}
                write_json(run / "run-signature.json", signature)
                store = StudyCandidates(run, signature)
                for step in steps:
                    store.capture(step, step * 10, self.weights, atomic_checkpoint)
                total = steps[-1]
                store.publish(total, total)
                self.assertEqual(list(registry(run)[1]), [f"step-{step}" for step in steps])
                for step in steps:
                    saved = store.data["candidates"].pop(str(step))
                    store.publish(total, total)
                    with self.assertRaisesRegex(ValueError, rf"Missing required selection checkpoints: \[{step}\]"):
                        registry(run)
                    store.data["candidates"][str(step)] = saved

    def test_pre_post_weights_shared_by_thresholds_and_durable_replay(self):
        self.update(0,3)
        durable = copy.deepcopy(self.store.data)
        prior = copy.deepcopy(self.weights.state_dict())
        self.update(1,4)
        orphan = self.store.data["candidates"]["2"]["path"]
        self.weights.load_state_dict(prior)
        self.store = StudyCandidates(self.run,self.sig,durable)
        self.update(1,4)
        d = self.store.data
        self.assertEqual(d["brackets"]["5"],d["brackets"]["6"])
        self.assertEqual(d["brackets"]["5"],{"before_step":1,"after_step":2,"before_rows":3,"after_rows":7})
        self.assertEqual(set(d["candidates"]),{"1","2"})
        self.assertEqual(d["candidates"]["2"]["path"],orphan)
        for k in ("1","2"):
            c=d["candidates"][k]
            contents=torch.load(self.run/c["path"],weights_only=True)
            self.assertEqual(contents["supervised_rows"],c["supervised_rows"])
            expected=prior["weight"] if k=="1" else prior["weight"]+1
            self.assertTrue(torch.equal(contents["model"]["weight"],expected))
        self.store.publish(2,3)
        self.assertEqual(json.loads((self.run/"study-candidates.json").read_text())["unreached_milestones"],[100])
        with self.assertRaisesRegex(ValueError,"complete study"):
            registry(self.run)
        (self.run/orphan).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError,"differs"):
            StudyCandidates(self.run,self.sig,copy.deepcopy(d))

    def panel(self, candidates, law, challenger_accept=3, missing=False):
        folder=self.run/law
        folder.mkdir(exist_ok=True)
        sig=self.sig
        rows=RegeneratedRows(self.val,split="validation_selection",revision=sig["teacher_revision"])
        inputs=list(selected_inputs(rows,sig["seed"],len(rows))); rows.close()
        run={k:"test" for k in ("timing","torch","gpu_model","cuda_runtime","transformers","evaluation_source_sha256")}
        gpu = "11111111-1111-1111-1111-111111111111" if law == "greedy" else "22222222-2222-2222-2222-222222222222"
        run.update(visible_devices=1,gpu_uuid=gpu,gpu_model="NVIDIA H100",job_id="123",package_versions=sig["runtime"],
                   selection_sha256=sig["validation_sha256"],teacher_revision=sig["teacher_revision"],seed=sig["seed"],
                   requested_turns=len(inputs),repetitions=2,warmup_turns_per_candidate_repeat=1,comparison="curriculum",
                   candidate_order=list(candidates),checkpoint_sha256={k:v["sha256"] for k,v in candidates.items()},mode=law)
        write_json(folder/"run.json",run)
        with (folder/"cycles.jsonl").open("w") as dst:
            for k,c in candidates.items():
                for repeat in range(2):
                    for i,(id_,group,src,cut,_,seed) in enumerate(inputs):
                        if missing and k=="step-3" and repeat==1 and i==1: continue
                        accepted=challenger_accept if k=="step-3" else 1
                        print(json.dumps({"mode":law,"id":id_,"cut":cut,"seed":seed,"repeat":repeat,"step":c["step"],
                              "group_id":group,"source":src,"candidate":k,"gpu_uuid":gpu,"accepted":[accepted,0],"reached":[accepted+1,1],
                              "widths":[7,7],"work":{"emitted_tokens":accepted+2},"cycle_seconds":float(accepted+2)}),file=dst)
        protocol={k:sig[k] for k in ("rows_sha256","temperature","max_new_tokens","decode","seed","accumulation",
                   "warmup_steps","joint_steps","lr","clip","weight_decay","validation_prompts","source_sha256",
                   "runtime","screened_export","row_milestone")}
        summary={"run_sha256":sha_file(folder/"run.json"),"cycles_sha256":sha_file(folder/"cycles.jsonl"),
                 "protocol":{**protocol,"architecture":sig["config"]},
                 "curricula":{k:{name:sig[name] for name in ("warmup_input","refresh_anchors","warmup_steps","joint_steps")} for k in candidates},
                 "candidates":{k:{"cycles":len(inputs)*2} for k in candidates}}
        write_json(folder/"summary.json",summary)
        return folder

    def test_paired_selector_improves_performance_when_reached_kl_prefers_the_incumbent(self):
        candidates=self.make_candidates()
        for k,kl in (("step-2",.35),("step-3",.70)):
            candidates[k]["selection_diagnostics"]={"joint_reached_kl":kl}
        dirs=[self.panel(candidates,law) for law in ("greedy","stochastic")]
        data,_=checked_panel(dirs,self.sig,candidates,self.val)
        decision=decide(data,candidates,50)
        self.assertEqual(decision["selected"],"step-3")
        self.assertEqual(decision["comparisons"][0]["first_accepted_ci95"],[2,2])
        self.assertEqual(decision["phase_measurements"]["stochastic"]["step-3"]["phases"]["R1"]["reached"],8)
        dirs=[self.panel(candidates,law,challenger_accept=1) for law in ("greedy","stochastic")]
        data,_=checked_panel(dirs,self.sig,candidates,self.val)
        self.assertEqual(decide(data,candidates,50)["selected"],"step-2")

    def test_missing_law_or_missing_heldout_turn_fails(self):
        candidates=self.make_candidates()
        greedy=self.panel(candidates,"greedy")
        with self.assertRaisesRegex(ValueError,"Both greedy"):
            checked_panel([greedy],self.sig,candidates,self.val)
        stochastic=self.panel(candidates,"stochastic",missing=True)
        with self.assertRaisesRegex(ValueError,"Incomplete fixed"):
            checked_panel([greedy,stochastic],self.sig,candidates,self.val)

    def test_per_law_receipt_rejects_mixed_physical_gpus_even_with_matching_file_hashes(self):
        candidates=self.make_candidates()
        folder=self.panel(candidates,"greedy")
        _, ev=checked_panel([folder],self.sig,candidates,self.val,required_laws=("greedy",))
        self.assertEqual(ev["greedy"]["job_id"],"123")
        raw=folder/"cycles.jsonl"
        data=[json.loads(line) for line in raw.read_text().splitlines()]
        data[1]["gpu_uuid"]="22222222-2222-2222-2222-222222222222"
        raw.write_text("".join(json.dumps(v)+"\n" for v in data))
        summary=folder/"summary.json"
        changed=json.loads(summary.read_text())
        changed["cycles_sha256"]=sha_file(raw)
        write_json(summary,changed)
        with self.assertRaisesRegex(ValueError,"unpaired"):
            checked_panel([folder],self.sig,candidates,self.val,required_laws=("greedy",))

    def test_curriculum_duration_and_verified_actual_row_brackets(self):
        candidates = self.make_candidates()
        longer = {**self.sig, "warmup_steps":2, "joint_steps":4,"refresh_anchors":32}
        a, ca = comparison_fields(self.sig,"curriculum")
        b, cb = comparison_fields(longer,"curriculum")
        self.assertEqual(a,b)
        self.assertNotEqual(ca,cb)
        self.assertNotEqual(comparison_fields(self.sig,"architecture")[0],comparison_fields(longer,"architecture")[0])
        self.assertNotEqual(a,comparison_fields({**longer,"lr":0.3},"curriculum")[0])
        after = candidates["step-2"]
        path = self.run / after["path"]
        record = torch.load(path,weights_only=True)
        match = bracket_identity(path,after["sha256"],record,5,"after")
        self.assertEqual((match["before_rows"],match["actual_rows"],match["difference_from_milestone"]),(3,7,2))
        with self.assertRaisesRegex(ValueError,"registered side"):
            bracket_identity(path,after["sha256"],record,5,"before")
        with self.assertRaisesRegex(ValueError,"did not bracket"):
            bracket_identity(path,after["sha256"],record,100,"after")

    def test_plan_registers_correct_mixed_law_commands_and_exact_work(self):
        self.make_candidates()
        teacher=self.run/"teacher.json"
        write_json(teacher,{"model_id":"Qwen/Qwen3-8B","revision":self.sig["teacher_revision"]})
        out=io.StringIO()
        args=["selector","plan","--run",str(self.run),"--selection",str(self.val),"--teacher-snapshot",str(teacher)]
        with patch("sys.argv",args), redirect_stdout(out):
            main()
        result=json.loads(out.getvalue())
        self.assertTrue(result["evaluation_python"].endswith("envs/team-peagle-cu124-py310/bin/python"))
        self.assertEqual(result["evaluation_runtime"],self.sig["runtime"])
        self.assertEqual((result["measured_cycles"],result["warmup_cycles"]),(32,16))
        self.assertEqual([cmd[cmd.index("--decode")+1] for cmd in result["python_arguments"]],["greedy","stochastic"])
        self.assertTrue(all(cmd[cmd.index("--compare")+1]=="curriculum" and cmd.count("--candidate")==2
                            for cmd in result["python_arguments"]))

    def test_failed_reselection_leaves_previous_selection_intact_and_enforces_panel_size(self):
        candidates=self.make_candidates()
        directories=[self.panel(candidates,law) for law in ("greedy","stochastic")]
        args=["selector","select","--run",str(self.run),"--selection",str(self.val)]
        for folder in directories:
            args += ["--measurement",str(folder)]
        with patch("sys.argv",args):
            main()
            selected=self.run/"selected-checkpoint.json"
            previous=selected.read_bytes()
            runfile=directories[0]/"run.json"
            changed=json.loads(runfile.read_text())
            changed["requested_turns"]=2
            write_json(runfile,changed)
            summaryfile=directories[0]/"summary.json"
            summary=json.loads(summaryfile.read_text())
            summary["run_sha256"]=sha_file(runfile)
            write_json(summaryfile,summary)
            with self.assertRaisesRegex(ValueError,"complete set"):
                main()
            self.assertEqual(selected.read_bytes(),previous)
