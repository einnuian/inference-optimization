import hashlib
import random
from pathlib import Path
import unittest
import torch

from training.duration_compatibility import ALIGNED_TRAINER, ORIGINAL_TRAINER, common_trainer_sources
from training.train_reserve import TrainingRows, data_cursor
from training.cluster.curriculum_gate import gate


class DummyRows:
    row_for=TrainingRows.row_for
    anchor=TrainingRows.anchor
    def __init__(self,seed=42):
        self.seed=seed
        self.training_indices=list(range(31))
        self.epoch=self.permutation=None
    def __getitem__(self,i):
        return {"id":str(i),"prompt_ids":[1,i],"completion_ids":[2,3,4,i,5]}


class DurationTests(unittest.TestCase):
    def test_joint_turn_cut_decode_and_proposal_rng_match_after_extra_pass(self):
        def stream(warmup,offset,phase_step):
            rows=DummyRows()
            result=[]
            for micro in range(5):
                c=data_cursor(warmup+phase_step,micro,5,warmup,offset)
                value=float(torch.rand((),generator=torch.Generator().manual_seed(42+c)))
                result.append((rows.anchor(c),c%2,value))
            return result
        for joint in range(6):
            self.assertEqual(stream(6,None,joint),stream(12,6,joint))
            self.assertNotEqual(stream(6,None,joint),stream(12,None,joint))
        for step in range(12):
            self.assertEqual(data_cursor(step,3,5,12,6),5*step+3)

    def test_only_reviewed_trainer_versions_compare(self):
        import training.train_reserve
        current=hashlib.sha256(Path(training.train_reserve.__file__).read_bytes()).hexdigest()
        baseline={"warmup_steps":7,"joint_steps":7,"source_sha256":{"train_reserve.py":ORIGINAL_TRAINER,"other.py":"same"}}
        extra={**baseline,"warmup_steps":14,"joint_cursor_start_step":7,"source_sha256":{**baseline["source_sha256"],"train_reserve.py":ALIGNED_TRAINER}}
        self.assertEqual(common_trainer_sources(baseline),common_trainer_sources(extra))
        # Historical duration evidence remains restricted to its two reviewed trainers.
        with self.assertRaises(ValueError):
            common_trainer_sources({**extra,"source_sha256":{**extra["source_sha256"],"train_reserve.py":current}})
        with self.assertRaises(ValueError):
            common_trainer_sources({**extra,"joint_cursor_start_step":14})
        with self.assertRaises(ValueError):
            common_trainer_sources({**extra,"source_sha256":{"train_reserve.py":"wrong"}})

    def test_graph_only_releases_study_after_both_laws_and_a_scientific_pass(self):
        from tools.build_duration_study_units import specs
        from training.cluster.reserve_study import ARMS
        u=specs(Path("/cluster/root"),"a"*40,"b"*40,"c"*40)
        indexed={v["id"]:v for v in u}
        find=lambda name:indexed["duration-"+name+"-aaaaaaaa"]
        self.assertEqual(len(u),41)
        self.assertEqual(len(find("plan")["requires_units"]),9)
        self.assertIn("training-stochastic-b-a128-bbbbbbbb",find("plan")["requires_units"])
        self.assertFalse(any("curriculum-decision" in d for q in u for d in q["requires_units"]))
        self.assertEqual(find("terminal-greedy")["walltime_estimates"][0]["field"],"axes.terminal.greedy.required_seconds")
        self.assertEqual(len(find("decision")["requires_units"]),6)
        self.assertIn({"status":"measured","cap_decision":"eligible","duration_decision":"paired_one_and_two_passes"},
                      [x.get("fields") for x in find("freeze")["requires_files"]])
        for arm in ARMS:
            t=find("100k-"+arm)
            self.assertIn(find("freeze")["id"],t["requires_units"])
            self.assertIn("data-100k-screen-cccccccc",t["requires_units"])
            if arm!="recurrent16":
                self.assertIn(find("window-"+arm)["id"],t["requires_units"])
            self.assertEqual(t["min_free_bytes"],80*1024**3)
            self.assertEqual(t["walltime_estimates"][0]["field"],"slowest_selected_pilot_update_seconds")
            self.assertEqual(len(find("100k-select-"+arm)["requires_units"]),2)

    def test_shortest_qualifying_duration_precedes_work_tie_break(self):
        labels=["a8","a32","a128","a8-w2","a32-w2","a128-w2"]
        metrics=lambda l:{"first_round_accepted_difference":{"ci95":[l,.7]},"committed_throughput_relative_difference":{"ci95":[0,.1]}}
        panels={axis:{law:{a+"=>"+b:metrics(.05) for a in labels+["initial"] for b in labels if a!=b}
                      for law in ("greedy","stochastic")} for axis in ("before","after","terminal")}
        work={k:{"warmup":{"totals":{"supervised_prediction_rows":1 if "-w2" in k else 2,"teacher_token_rows":10}}} for k in labels}
        self.assertEqual(gate(panels,work)["selected_arm"],"a8")
        for k in labels[:3]:
            panels["terminal"]["stochastic"]["initial=>"+k]=metrics(0.)
        self.assertEqual(gate(panels,work)["selected_arm"],"a8-w2")

    def test_architecture_receipt_binds_control_queries_and_optimizer_memory(self):
        from training.profile_training_window import checked_architecture_window
        identity={"mode":"always_refresh","states":16}
        gpu={"name":"H100","visible_devices":1,"bf16":True,"uuid":"aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa","bytes":900}
        rows=[{"scenario":"endpoint" if i<3 else "four_rounds","iteration":1 if i%2 else 2,"adam_step":i,
               "grad_norm":1.,"loss":.2,"seconds":2.,"device_total":900,"max_memory_allocated":500,
               "max_memory_reserved":600,"observed_context":8192 if i<3 else 8185,
               "branch":{"queries":[7]*4,"widths":[7]*4,"loss_rows":10}} for i in range(1,5)]
        receipt={"status":"passed","identity":identity,"job_id":"123","allocation":gpu,"iterations":rows}
        checked_architecture_window(receipt,identity)
        rows[-1]["branch"]["queries"]=[16,16,16,7]
        with self.assertRaises(ValueError):
            checked_architecture_window(receipt,identity)

    def test_frozen_study_covers_ten_contiguous_pass_intervals(self):
        from training.train_reserve import data_cursor
        passes=4
        for warm in (1,2):
            start=warm*passes
            cursors=[data_cursor(step,micro,3,start,start) for step in range(10*passes) for micro in range(3)]
            self.assertEqual(cursors,list(range(10*passes*3)))

    def test_six_executable_fixture_receipts_reconstruct_the_same_joint_panel(self):
        import json
        import tempfile
        from training.candidate_retention import sha_file,write_json
        from training.cluster.curriculum_gate import inventory
        from training.cluster.unattended_training import TARGET
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            first,second="b"*40,"d"*40
            selection=root/"data/screened-v1/10k/validation-selection.jsonl"
            selection.parent.mkdir(parents=True)
            selection.write_bytes(b"selection")
            write_json(root/"teacher-snapshot.json",{"revision":TARGET})
            rng=torch.Generator().manual_seed(42).get_state()
            for warmup in (1,2):
                for cap in (8,32,128):
                    label=f"a{cap}"+("-w2" if warmup==2 else "")
                    run=root/f"study-v1/10k/b-{label}-s42"
                    run.mkdir(parents=True)
                    sig=dict(rows_sha256="rows",temperature=1.,max_new_tokens=32,decode="alternating",seed=42,accumulation=512,lr=5.e-5,
                             clip=1.,weight_decay=.01,validation_prompts=128,source_sha256={"train_reserve.py":ORIGINAL_TRAINER if warmup==1 else ALIGNED_TRAINER},
                             runtime={"torch":"test","transformers":"test"},screened_export={"rung":"10k"},row_milestone=[5],
                             config={"refresh_layers":(1,9,17,25,33)},warmup_input="teacher_forced",refresh_anchors=cap,
                             warmup_steps=warmup,joint_steps=1,teacher_revision=TARGET,validation_sha256=sha_file(selection))
                    if warmup==2:
                        sig["joint_cursor_start_step"]=1
                    write_json(run/"run-signature.json",sig)
                    torch.save({"kind":"cpu_rng_initialization","step":0,"signature":sig,"torch_rng_state":rng},run/"initialization.pt")
                    total=warmup+1
                    candidates={}
                    for step in (0,1,total):
                        weight=run/f"weight-{step}.pt"
                        weight.write_bytes(str(step).encode())
                        candidates[str(step)]={"path":weight.name,"step":step,"supervised_rows":step*8,"sha256":sha_file(weight),
                                               "selection_diagnostics":{"joint_reached_kl":.5,"turns":128,"rounds":256,"loss_rows":256}}
                    write_json(run/"study-candidates.json",{"total_steps":total,"completed_steps":total,"study_complete":True,
                       "milestones":[5],"unreached_milestones":[],"brackets":{"5":{"before_rows":0,"after_rows":8,"before_step":0,"after_step":1}},
                       "candidates":candidates})
                    with (run/"optimizer-work.jsonl").open("w") as fp:
                        for i in range(total):
                            print(json.dumps({"step":i+1,"phase":"warmup" if i<warmup else "joint",
                                 "training_work":{"turn_exposures":512,"supervised_prediction_rows":8,"teacher_token_rows":80},
                                 "gpu_training_timing":[{"training_step_wall_seconds":4.,"kernel_busy_seconds":None}]}),file=fp)
                    write_json(run/"training-complete.json",{"arm":"b-"+label,"status":"passed","teacher_revision":TARGET,
                       "source_commit":first if warmup==1 else second,"signature_sha256":sha_file(run/"run-signature.json"),
                       "study_candidates_sha256":sha_file(run/"study-candidates.json")})
            plan=inventory(root,first,duration_source=second,verify_weights=True)
            self.assertEqual(len(plan["source_history"]),6)
            self.assertEqual(len(plan["candidates"]["terminal"]),7)
            self.assertTrue(all(x["joint_cursor_start_step"]==1 for x in plan["source_history"].values()))
            self.assertEqual(plan["training_work"]["a128-w2"]["warmup"]["totals"]["turn_exposures"],1024)
            with self.assertRaises(ValueError):
                inventory(root,first,duration_source="wrong")

    def test_100k_checkpoint_keeps_incumbent_when_one_law_regresses(self):
        from training.select_reserve_checkpoint import decide,safeguards_required
        rows={}
        for law,challenger in (("greedy",5),("stochastic",1)):
            rows[law]={}
            for label,a in (("early",2),("late",challenger)):
                rows[law][label]={i:(str(i),"s",[a],[a+1],[7],a+1,float(a+1)) for i in range(4)}
        candidates={"early":{"step":2},"late":{"step":3}}
        self.assertEqual(decide(rows,candidates,40)["selected"],"late")
        guarded=decide(rows,candidates,40,per_law_safeguard=True)
        self.assertEqual(guarded["selected"],"early")
        self.assertLess(guarded["comparisons"][0]["per_law_intervals"]["stochastic"][0][0],-.10)
        self.assertTrue(safeguards_required({"screened_export":{"rung":"100k"}}))
        self.assertFalse(safeguards_required({"screened_export":{"rung":"10k"}}))

    def test_law_admission_uses_original_receipts_and_worker_limits(self):
        import os
        import tempfile
        from training.candidate_retention import sha_file,write_json
        from training.cluster.queue_dependencies import required_seconds
        from training.panel_admission import law_cost, write_bound

        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve()
            folder=root/"greedy"
            folder.mkdir()
            marker=folder/"attempt-identity.json"
            runfile=folder/"run.json"
            raw=folder/"cycles.jsonl"
            summary=folder/"summary.json"
            completed=folder/"completed-law.json"
            identity={"law":"greedy","plan_sha256":"x"}
            write_json(marker,{"identity":identity,"job_id":"123"})
            write_json(runfile,{"job_id":"123","gpu_uuid":"aaa","candidate_order":["early","late"],
                              "repetitions":2,"requested_turns":3,"warmup_turns_per_candidate_repeat":2})
            raw.write_bytes(b"registered raw records\n")
            result={"run_sha256":sha_file(runfile),"cycles_sha256":sha_file(raw),
                    "candidates":{"early":{"total_including_prefill_seconds":3.,"cycles":6},
                                  "late":{"total_including_prefill_seconds":6.,"cycles":6}}}
            write_json(summary,result)
            evidence={"gpu_uuid":"aaa","job_id":"123","summary_sha256":sha_file(summary),
                      "run_sha256":sha_file(runfile),"cycles_sha256":sha_file(raw)}
            write_json(completed,{"status":"passed","identity":identity,"evidence":evidence})
            os.utime(marker,(100,100))
            os.utime(summary,(130,130))
            observation=law_cost(folder,evidence)
            self.assertEqual(observation["prior_cycles_including_warmup"],20)
            self.assertEqual(observation["seconds_per_cycle"],1.5)
            self.assertFalse(observation["whole_allocation_fallback"])

            def admission(name, cycles, observed):
                path=root/(name+".json")
                obs={"terminal":{"greedy":[observed],"stochastic":[observed]}}
                write_bound(path,{"pilot":sha_file(completed)},["terminal"],{"terminal":cycles},obs,1.25)
                request={"min_remaining_seconds":3600,"walltime_estimates":[{"path":path.name,
                         "field":"axes.terminal.greedy.required_seconds","multiplier":1,"padding_seconds":0}]}
                return required_seconds(root,request)

            self.assertEqual(admission("short",100,observation),3600)
            self.assertEqual(admission("terminal",6370,observation),12544)
            os.utime(summary,(95,95))
            fallback=law_cost(folder,evidence)
            self.assertTrue(fallback["whole_allocation_fallback"])
            self.assertEqual(admission("fallback",100,fallback),42600)
            with self.assertRaises(ValueError):
                admission("too-long",50000,observation)
            raw.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                law_cost(folder,evidence)
