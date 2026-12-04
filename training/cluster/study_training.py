"""Advance each native arm to the registered ten-pass study after checking its completed pilot."""
import argparse
import json
import math
import os
from pathlib import Path
import sys

from .unattended_training import G,NATIVE,PANEL,TARGET,cli,immutable_record,input_data,read
from .run_released_queue import pinned_environment,rendezvous
from ..audit_training_exposure import collect, summarize
from ..candidate_retention import sha_file, write_json


def native_pilot(root, arm, pilot_source):
    pilot=root/"study-v1/10k"/f"{arm}-s42"
    complete=read(pilot/"training-complete.json")
    signature=read(pilot/"run.json")
    execution=read(pilot/"execution-plan.json")
    screened=input_data(root,root/"data/screened-v1/10k")
    through=signature["total_steps"]
    if (complete["status"]!="passed" or complete["source_commit"]!=pilot_source
            or complete["arm"]!=arm or complete["teacher_revision"]!=TARGET or signature["method"]!=arm
            or signature["native_validation_panel"]["ordered_ids"]!=execution["validation_panel"]["ids"]
            or signature["global_batch"]!=G or signature["epochs"]!=2 or signature["seed"]!=42
            or len(signature["native_validation_panel"]["ordered_ids"])!=PANEL or signature["training_eligibility"]!=screened["training_eligibility"]
            or through!=2*(signature["train_turns"]//G) or through!=complete["optimizer"]["checkpoint_step"]
            or complete["signature_sha256"]!=sha_file(pilot/"run.json") or complete["plan_sha256"]!=sha_file(pilot/"execution-plan.json")):
        raise ValueError("Native pilot source, screened turns, validation panel, optimizer or checkpoint identity differs")
    selected=read(pilot/"selected.json")
    if (complete["candidate"]!=selected["candidate"] or complete["selection"]!=selected
            or sha_file(pilot/selected["candidate"])!=complete["sha256"]):
        raise ValueError("Pilot selection no longer identifies the verified native weights")
    records, attempts=collect(pilot/"optimizer-work.jsonl",through)
    for event in records:
        if (not all(math.isfinite(event[k]) for k in ("native_loss","grad_norm","lr"))
                or event["grad_norm"] < 0 or event["lr"] < 0
                or not event["gpu_training_timing"] or any(not math.isfinite(t["training_step_wall_seconds"])
                    or t["training_step_wall_seconds"] <= 0 for t in event["gpu_training_timing"])):
            raise ValueError("Pilot optimizer, loss or measured update duration is invalid")
    if not any(event["grad_norm"] > 0 and event["lr"] > 0 for event in records):
        raise ValueError("Native pilot had no optimizer update with a positive learning rate and gradient")
    curve=[]
    for epoch in (1,2):
        item=read(pilot/f"epoch-{epoch:02d}.json")
        if (item["epoch"]!=epoch or item["selection_turns"]!=PANEL or item["prediction_weight"]<=0
                or not math.isfinite(item["prediction_weight"]) or not math.isfinite(item["selection_native_loss"])):
            raise ValueError("Native validation lacks a complete finite two-epoch curve")
        curve.append(item)
    work=summarize(records,{})
    if (work["totals"]["turn_exposures"]!=through*G or work["totals"]["teacher_token_rows"]<=0
            or work["totals"]["supervised_prediction_rows"]<=0 or work["rank_summed_step_wall_seconds"]<=0):
        raise ValueError("Pilot exposure differs from the registered turn and supervision counts")
    return {"status":"passed","arm":arm,"target_revision":TARGET,"pilot_source":pilot_source,
            "pilot_complete_sha256":sha_file(pilot/"training-complete.json"), "epochs":curve,
            "selected_weight_sha256":complete["sha256"],"through":through,"attempts":attempts,"work":work,
            "global_batch":G,"train_epochs":10,"initialization_seed":42,
            "continuation":"Fresh native initialization on the screened 100K rung; ten passes using the registered native objective."}


def train(root,arm,pilot_source):
    from ..qualify_h100 import check_state
    from ..qualification_probe import allocation
    from ..train_native import main as optimizer
    device=allocation()
    gate=root/"study-v1/gates"/f"native-{arm}-100k.json"
    if read(gate)!=native_pilot(root,arm,pilot_source):
        raise ValueError("The native 100K admission receipt differs from its verified pilot")
    data=root/"data/screened-v1/100k"
    evidence=input_data(root,data)
    run=root/"study-v1/100k"/f"{arm}-s42"
    run.mkdir(parents=True,exist_ok=True)
    args=["--purpose","study","--method",arm,"--seed","42","--epochs","10","--global-batch",str(G),
          "--teacher-snapshot",str(root/"teacher-snapshot.json"),"--deepspec-root",str(root/"sources/deepspec"),
          "--train",str(data/"train.jsonl"),"--selection",str(data/"validation-selection.jsonl"),
          "--run-dir",str(run),"--retain-selected-only"]
    immutable_record(run/"execution-plan.json",{"source_commit":Path.cwd().name,"args":args,"gate_sha256":sha_file(gate),
                     "data_sha256":sha_file(data.parent/"100k-training-inputs.json")})
    with cli(args):
        code=optimizer()
    if code:
        return code
    checkpoint=run/"latest.pt"
    state=check_state(checkpoint,arm)
    sig=read(run/"run.json")
    if state["checkpoint_step"]!=10*(evidence["training_eligibility"]["eligible_turns"]//G) or sig["training_eligibility"]!=evidence["training_eligibility"]:
        raise ValueError("Native 100K optimizer stopped before its registered full exposure")
    selected=read(run/"selected.json")
    chosen=run/selected["candidate"]
    weight_sha=sha_file(chosen)
    if read(run/"candidate-records"/(chosen.name+".json"))["sha256"]!=weight_sha:
        raise ValueError("Native 100K selected weights failed validation")
    write_json(run/"training-complete.json",{"status":"passed","arm":arm,"rung":"100k","teacher_revision":TARGET,
               "source_commit":Path.cwd().name,"execution_plan_sha256":sha_file(run/"execution-plan.json"),
               "signature_sha256":sha_file(run/"run.json"),"optimizer":state,"allocation":device,
               "checkpoint_sha256":sha_file(checkpoint),"selected":selected,"selected_sha256":weight_sha})
    return 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("gate","train"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--pilot-source",required=True)
    p.add_argument("--arm",choices=NATIVE,required=True)
    a=p.parse_args()
    root=a.root.resolve()
    source=Path.cwd().resolve()
    if source.parent!=root/"source-releases" or len(source.name)!=40:
        raise ValueError("Use the immutable study source release")
    env=pinned_environment(source)
    if a.action=="gate":
        result=native_pilot(root,a.arm,a.pilot_source)
        dest=root/"study-v1/gates"
        dest.mkdir(exist_ok=True,parents=True)
        immutable_record(dest/f"native-{a.arm}-100k.json",result)
        return 0
    with rendezvous(root,env) as leased:
        os.environ.update(leased)
        return train(root,a.arm,a.pilot_source)


if __name__=="__main__":
    sys.exit(main())
