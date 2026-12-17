"""Train the registered Experiment 2 controls after each decoding law supports a frozen pilot recipe."""
import argparse
import os
from pathlib import Path
import sys

from .run_released_queue import pinned_environment
from .unattended_training import G,PANEL,TARGET,cli,immutable_record,input_data,read,selection,selection_panel
from ..candidate_retention import sha_file,write_json
from ..qualification_probe import allocation

ARMS={"recurrent16":("recurrent",16),"recurrent7":("recurrent",7),"reset16":("matched_fresh",16),
      "stopgrad16":("stop_reserve_grad",16),"fresh16":("always_refresh",16)}


def frozen_recipe(root):
    from .curriculum_gate import gate
    folder=root/"study-v1/10k/cross-duration"
    path=folder/"decision.json"
    decision=read(path)
    plan=read(folder/"plan.json")
    out=gate(decision["contrasts"],decision["training_work"])
    labels={f"a{cap}{suffix}" for cap in (8,32,128) for suffix in ("","-w2")}
    if (set(plan["training_work"])!=labels or decision["status"]!="measured"
            or decision["duration_decision"]!="paired_one_and_two_passes"
            or any(decision[k]!=v for k,v in out.items()) or decision["plan_sha256"]!=sha_file(folder/"plan.json")
            or decision["training_work"]!=plan["training_work"] or decision["bracket_exposure"]!=plan["brackets"]
            or set(decision["coverage"])!={"before","after","terminal"} or decision["source_history"]!=plan["source_history"]
            or any(set(val)!={"greedy","stochastic"} for val in decision["coverage"].values())
            or out["cap_decision"]!="eligible"):
        raise ValueError("The registered six-arm decision lacks supported per-law margins, learning or complete coverage")
    chosen=out["selected_arm"]
    return {"status":"passed","cap":out["eligible_refresh_anchor_cap"],"warmup_passes":out["eligible_warmup_passes"],
            "selected_arm":chosen,"decision_sha256":sha_file(path),"target_revision":TARGET,
            "slowest_selected_pilot_update_seconds":plan["training_work"][chosen]["slowest_optimizer_update_seconds"],
            "joint_cursor_start_nominal_pass":out["eligible_warmup_passes"],"total_study_passes":10}


def main():
    from ..train_reserve import main as train
    from ..qualify_h100 import check_state
    from ..select_reserve_checkpoint import registry
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","train","plan","greedy","stochastic","select"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--arm",choices=ARMS)
    a=p.parse_args()
    root=a.root.resolve()
    source=Path.cwd().resolve()
    if source.parent!=root/"source-releases" or len(source.name)!=40:
        raise ValueError("Use an immutable 100K source release")
    os.environ.update(pinned_environment(source))
    recipe=frozen_recipe(root)
    receipt=root/"study-v1/10k/cross-duration/100k-recipe.json"
    if a.action=="freeze":
        immutable_record(receipt,recipe)
        return 0
    if not a.arm or read(receipt)!=recipe:
        raise ValueError("Study training requires the verified frozen duration recipe and a registered architecture")
    data=root/"data/screened-v1/100k"
    run=root/"study-v1/100k"/f"b-{a.arm}-s42"
    cap,warm,decision_sha=recipe["cap"],recipe["warmup_passes"],recipe["decision_sha256"]
    if a.action!="train":
        code=selection(root,a.action,data,run)
        if not code and a.action=="plan":
            from ..panel_admission import bounds
            plan=read(run/"selection-plan.json")
            cycles=plan["candidates"]*plan["repetitions_per_law"]*(plan["turns_per_law"]+2)
            bounds(root/"study-v1/10k/cross-duration",("terminal",),{"terminal":cycles},run/"panel-admission.json",multiplier=2.)
        return code
    allocation_info=allocation()
    evidence=input_data(root,data)
    per=evidence["training_eligibility"]["eligible_turns"]//G
    mode,states=ARMS[a.arm]
    run.mkdir(parents=True,exist_ok=True)
    args=["--purpose","study","--teacher-snapshot",str(root/"teacher-snapshot.json"),"--run-dir",str(run),
          "--rows",str(data/"train.jsonl"),"--validation-rows",str(data/"validation-selection.jsonl"),
          "--seed","42","--accumulation",str(G),"--mode",mode,"--states",str(states),"--warmup-input","teacher_forced",
          "--refresh-anchors",str(cap),"--warmup-steps",str(warm*per),"--joint-steps",str((10-warm)*per),
          "--joint-cursor-start-step",str(warm*per),"--row-milestone",str(7*G*per),"--validation-prompts",str(PANEL)]
    immutable_record(run/"execution-plan.json",{"args":args,"rung":"100k","source_commit":source.name,
                     "frozen_pilot_decision_sha256":decision_sha,"inputs_sha256":sha_file(data.parent/"100k-training-inputs.json"),
                     "registered_panel":selection_panel(data,evidence["selection_turns"],42),
                     "selected_warmup_passes":warm,"selected_refresh_cap":cap,"joint_passes":10-warm})
    with cli(args+(["--resume"] if (run/"run-signature.json").exists() else [])):
        code=train()
    if code:
        return code
    signature,candidates=registry(run)
    state=check_state(run/"checkpoint.pt","b")
    if (state["checkpoint_step"]!=10*per or signature["training_eligibility"]!=evidence["training_eligibility"]
            or signature["config"]["mode"]!=mode or signature["config"]["states"]!=states):
        raise ValueError("The 100K Experiment 2 study ended with incompatible optimizer or configuration evidence")
    write_json(run/"training-complete.json",{"status":"passed","rung":"100k","arm":a.arm,"teacher_revision":TARGET,
               "source_commit":source.name,"registration_sha256":sha_file(run/"execution-plan.json"),"optimizer":state,
               "checkpoint_sha256":sha_file(run/"checkpoint.pt"),"signature_sha256":sha_file(run/"run-signature.json"),
               "study_candidates_sha256":sha_file(run/"study-candidates.json"),"eligible_joint_count":len(candidates),
               "allocation":allocation_info})
    return 0


if __name__=="__main__":
    sys.exit(main())
