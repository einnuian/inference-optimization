"""Compare matched Experiment 2 pilot checkpoints and report the evidence for the next training rung."""
import argparse
import fcntl
from importlib.metadata import version
import itertools
import json
import math
import os
from pathlib import Path
import signal
import sys

from .run_released_queue import pinned_environment, run_child, terminate
from .run_selection_law import one_attempt
from .unattended_training import G,PANEL,TARGET,cli,immutable_record,read
from ..candidate_retention import sha_file, write_json
from ..select_reserve_checkpoint import LAWS, checked_panel, registry
from ..audit_training_exposure import collect, summarize
from ..compare_reserve_pilot import collect_cycles, estimate
from ..measure_reserve_candidates import comparison_fields, evaluation_sources

CAPS=(8,32,128)
PANELS=("before","after","terminal")


def inventory(root,pilot_source, *, verify_weights=False, duration_source=None):
    import torch
    snapshot=root/"teacher-snapshot.json"
    selection=root/"data/screened-v1/10k/validation-selection.jsonl"
    fixed, reference_rng, signature=None,None,None
    candidates={axis:{} for axis in PANELS}
    curricula, source_receipts, thresholds={}, {}, set()
    training_work, brackets, source_history = {}, {}, {}
    comparison = "duration" if duration_source else "curriculum"
    for warmup,cap in itertools.product((1,2) if duration_source else (1,),CAPS):
        label=f"a{cap}" if warmup==1 else f"a{cap}-w2"
        run=root/f"study-v1/10k/b-{label}-s42"
        complete=read(run/"training-complete.json")
        sig=read(run/"run-signature.json")
        identity, recipe=comparison_fields(sig,comparison)
        if (complete["arm"]!="b-"+label or complete["status"]!="passed" or complete["teacher_revision"]!=TARGET
            or complete["source_commit"]!=(pilot_source if warmup==1 else duration_source) or complete["signature_sha256"]!=sha_file(run/"run-signature.json")
            or complete["study_candidates_sha256"]!=sha_file(run/"study-candidates.json")
            or sig["validation_prompts"]!=PANEL or sig["accumulation"]!=G or sig["seed"]!=42
            or recipe["refresh_anchors"]!=cap or recipe["warmup_input"]!="teacher_forced" or warmup*recipe["joint_steps"]!=recipe["warmup_steps"]
            or (fixed is not None and fixed!=identity)):
            raise ValueError("The completed pilot has incompatible training data, exposures, architecture or source")
        fixed=identity
        signature=sig
        curricula[label]=recipe
        source_history[label]={"commit":complete["source_commit"],"training_sources":sig["source_sha256"],
                               "joint_cursor_start_step":sig.get("joint_cursor_start_step",sig["warmup_steps"])}
        saved=read(run/"study-candidates.json")
        if (not saved["study_complete"] or saved["completed_steps"]!=sig["warmup_steps"]+sig["joint_steps"]
                or saved["total_steps"]!=saved["completed_steps"]):
            raise ValueError("The pilot did not complete its registered joint exposure")
        if len(saved["milestones"])!=1 or saved["unreached_milestones"]:
            raise ValueError("The common supervised-row threshold lacks durable bracketing weights")
        target=saved["milestones"][0]
        thresholds.add(target)
        bracket=saved["brackets"][str(target)]
        terminal=saved["total_steps"]
        brackets[label]={"target_rows":target,**bracket,
                         "before_difference":bracket["before_rows"]-target,
                         "after_difference":bracket["after_rows"]-target}
        if not bracket["before_rows"] < target <= bracket["after_rows"]:
            raise ValueError("Registered supervised-row bracket fails to contain its target")
        records, attempts=collect(run/"optimizer-work.jsonl",terminal)
        warm,joint=records[:sig["warmup_steps"]],records[sig["warmup_steps"]:]
        training_work[label]={"warmup":summarize(warm,{}),"joint":summarize(joint,{}),
                              "slowest_optimizer_update_seconds":max(t["training_step_wall_seconds"] for row in records for t in row["gpu_training_timing"]),
                              "optimizer_work_sha256":sha_file(run/"optimizer-work.jsonl"),"recorded_attempts":attempts}
        for phase, logs in (("warmup",warm),("joint",joint)):
            work=training_work[label][phase]
            if (any(row["phase"]!=phase or any(not math.isfinite(t["training_step_wall_seconds"]) or
                    t["training_step_wall_seconds"]<=0 for t in row["gpu_training_timing"]) for row in logs)
                    or work["rank_summed_step_wall_seconds"]<=0 or
                    min(work["totals"]["supervised_prediction_rows"],work["totals"]["teacher_token_rows"])<=0):
                raise ValueError("Per-cap measured warmup or joint work lacks valid execution evidence")
        for axis,step in (("before",bracket["before_step"]),("after",bracket["after_step"]),("terminal",terminal)):
            row=saved["candidates"][str(step)]
            weight=run/row["path"]
            if not weight.is_file() or (verify_weights and sha_file(weight)!=row["sha256"]):
                raise ValueError("A registered pilot candidate changed")
            if axis=="terminal":
                diag=row["selection_diagnostics"]
                if not math.isfinite(diag["joint_reached_kl"]) or diag["rounds"]<=diag["turns"] or diag["loss_rows"]<=0:
                    raise ValueError("Terminal validation lacks finite KL and reached recurrent rounds")
            candidates[axis][label]={**row,"path":str(weight)}
        source_receipts[label]=sha_file(run/"training-complete.json")
        init=run/"initialization.pt"
        record=torch.load(init,map_location="cpu",weights_only=True)
        if json.loads(json.dumps(record["signature"]))!=sig or record["step"]!=0 or record["kind"]!="cpu_rng_initialization":
            raise ValueError("Experiment 2 initialization is inconsistent with the training signature")
        rng=record["torch_rng_state"]
        if reference_rng is None:
            reference_rng=rng.clone()
            candidates["terminal"]["initial"]={"path":str(init),"sha256":sha_file(init),"step":0}
            curricula["initial"]=recipe
        elif not torch.equal(reference_rng,rng):
            raise ValueError("The pilot caps did not share the same initialization RNG state")
    if len(thresholds)!=1 or len({c["joint_steps"] for c in curricula.values()})!=1:
        raise ValueError("The pilot lacks common row or joint exposure")
    if sha_file(selection)!=signature["validation_sha256"] or read(snapshot)["revision"]!=TARGET:
        raise ValueError("The selection corpus or frozen teacher changed")
    return {"teacher_sha256":sha_file(snapshot),"selection_sha256":sha_file(selection),"selection":str(selection),
            "teacher":str(snapshot),"pilot_receipts":source_receipts,"pilot_source":pilot_source,"duration_source":duration_source,"comparison":comparison,
            "evaluation_sources":evaluation_sources(),"threshold":thresholds.pop(),"curricula":curricula,
            "candidates":candidates,"training_work":training_work,"brackets":brackets,"source_history":source_history,"runtime":signature["runtime"],"reference_signature":signature}


def row_match(plan,axis):
    return None if axis=="terminal" else {"milestone":plan["threshold"],"side":axis}


def expected(plan,axis):
    labels=plan["candidates"][axis]
    return {k:plan["curricula"][k] for k in labels}


def measure_command(plan,axis,law,output):
    weights=plan["candidates"][axis]
    args=["--compare",plan["comparison"],"--selection",plan["selection"],"--teacher-snapshot",plan["teacher"],
          "--seed","42","--prompts",str(PANEL),"--decode",law,"--out",str(output),
          "--warmup-turns","2","--repeats",str(len(weights))]
    if axis!="terminal":
        args+=["--row-milestone",str(plan["threshold"]),"--bracket-side",axis]
    for label,record in weights.items():
        args+=["--candidate",label+"="+record["path"]]
    return args


def verify(plan,axis,dirs,laws):
    return checked_panel(dirs,plan["reference_signature"],plan["candidates"][axis],Path(plan["selection"]),
                         required_laws=laws,row_match=row_match(plan,axis),curricula=expected(plan,axis),comparison=plan["comparison"])


def gate(panels,training_work):
    decisions={}
    def passed(entry):
        return (entry["first_round_accepted_difference"]["ci95"][0]>=-.10 and
                entry["committed_throughput_relative_difference"]["ci95"][0]>=-.05)
    labels=list(training_work)
    def parameters(label):
        cap,_,suffix=label[1:].partition("-")
        return int(cap), 2 if suffix=="w2" else 1
    for label in labels:
        close=all(passed(panels[axis][law][f"{other}=>{label}"]) for other in labels if other!=label for axis in PANELS for law in LAWS)
        learned=all(panels["terminal"][law]["initial=>"+label]["first_round_accepted_difference"]["ci95"][0]>0 for law in LAWS)
        decisions[label]={"within_margins_on_all_panels":close,"learned_relative_to_initialization":learned}
    def ranked(label):
        actual=training_work[label]["warmup"]["totals"]
        cap,warmups=parameters(label)
        return warmups,actual["supervised_prediction_rows"],actual["teacher_token_rows"],cap
    selected=min((label for label in labels if all(decisions[label].values())),key=ranked,default=None)
    cap,warmups=parameters(selected) if selected else (None,None)
    return {"cap_decision":"eligible" if selected else "hold","eligible_refresh_anchor_cap":cap,
            "eligible_warmup_passes":warmups,"selected_arm":selected,"by_cap":decisions,
            "throughput_margin":.05,"acceptance_margin":.10}



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("plan","law","measure","decision"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--pilot-source",required=True)
    p.add_argument("--duration-source",help="Exact source release used by the three two-pass pilots")
    p.add_argument("--axis",choices=PANELS)
    p.add_argument("--law",choices=LAWS)
    a=p.parse_args()
    root=a.root.resolve()
    source=Path.cwd().resolve()
    if source.parent!=root/"source-releases" or len(source.name)!=40:
        raise ValueError("Use the immutable curriculum comparison package")
    env=pinned_environment(source)
    dest=root/"study-v1/10k"/("cross-duration" if a.duration_source else "cross-cap")
    dest.mkdir(exist_ok=True,parents=True)
    path=dest/"plan.json"
    plan=inventory(root,a.pilot_source,verify_weights=a.action=="plan",duration_source=a.duration_source)
    if a.action=="plan":
        immutable_record(path,plan)
        if a.duration_source:
            from ..panel_admission import pilot_bounds
            counts={axis:len(plan["candidates"][axis])**2*(PANEL+2) for axis in PANELS}
            pilot_bounds(root,PANELS,counts,dest/"panel-admission.json")
        return 0
    if read(path)!=plan:
        raise ValueError("The planned pilot inputs or weights changed")
    if a.action=="decision":
        panels,coverage={},{ }
        for axis in PANELS:
            dirs=[dest/(axis+"-"+law) for law in LAWS]
            _,coverage[axis]=verify(plan,axis,dirs,LAWS)
            for law,folder in zip(LAWS,dirs):
                complete=read(folder/"completed-law.json")
                if complete["evidence"]!=coverage[axis][law] or complete["status"]!="passed":
                    raise ValueError("Incomplete law measurements")
            labels=list(plan["training_work"])
            pairs=list(itertools.permutations(labels,2))
            if axis=="terminal":
                pairs.extend([("initial",label) for label in labels])
            panels[axis]={}
            for law, files in [*[(law,[folder/"cycles.jsonl"]) for law,folder in zip(LAWS,dirs)],
                               ("pooled_diagnostic",[folder/"cycles.jsonl" for folder in dirs])]:
                panels[axis][law]={}
                for ref,candidate in pairs:
                    groups=collect_cycles(files,(ref,candidate))
                    panels[axis][law][ref+"=>"+candidate]=estimate(groups,2000,42)
        write_json(dest/"decision.json",{"status":"measured","source_commit":source.name,"plan_sha256":sha_file(path),
                   "coverage":coverage,"contrasts":panels,"training_work":plan["training_work"],
                   "bracket_exposure":plan["brackets"],"source_history":plan["source_history"],"ordering":["shortest_eligible_warmup","actual_warmup_supervised_rows","actual_warmup_teacher_token_rows","cap"],
                   **gate(panels,plan["training_work"]),
                   "duration_decision":("paired_one_and_two_passes" if a.duration_source else "awaiting_two_pass_evidence")})
        return 0
    if not a.axis or not a.law:
        p.error("Law measurement requires a registered comparison and decoding law")
    output=dest/(a.axis+"-"+a.law)
    if a.action=="measure":
        from ..measure_reserve_candidates import main as measure
        with cli(measure_command(plan,a.axis,a.law,output)):
            measure()
        return 0
    job=os.environ.get("SLURM_JOB_ID")
    py=root.parent/"envs/team-peagle-cu124-py310/bin/python"
    if not job or Path(sys.prefix).resolve()!=py.parent.parent.resolve() or plan["runtime"]!={k:version(k) for k in ("torch","transformers")}:
        raise ValueError("Curriculum comparison requires a real allocation and the original training runtime")
    cmd=[str(py),"-m","training.cluster.curriculum_gate","measure","--root",str(root),"--pilot-source",a.pilot_source,
         "--axis",a.axis,"--law",a.law]
    if a.duration_source:
        cmd+=["--duration-source",a.duration_source]
    identity={"plan_sha256":sha_file(path),"axis":a.axis,"law":a.law,"source":source.name,"argv":cmd}
    stop={"signal":None,"child":None}
    def stopped(sig,frame):
        stop["signal"]=sig
        terminate(stop["child"])
    for sig in (signal.SIGUSR1,signal.SIGTERM):
        signal.signal(sig,stopped)
    def evidence(original_job):
        record=read(output/"run.json")
        if record["job_id"]!=original_job or record["evaluation_source_sha256"]!=plan["evaluation_sources"]:
            raise ValueError("The completed comparison used another allocation or inference source")
        return verify(plan,a.axis,[output],(a.law,))[1][a.law]
    with (dest/("."+output.name+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lease=[lock.fileno()]
        if "HPML_WORK_LEASE_FD" in env:
            lease.append(int(env["HPML_WORK_LEASE_FD"]))
        return one_attempt(output,identity,job,lambda:run_child(cmd,env,lease,stop),evidence,stop)


if __name__=="__main__":
    sys.exit(main())
