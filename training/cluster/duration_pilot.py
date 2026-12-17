"""Train a second warmup pass at an already-qualified cap with identical joint data, cuts and RNG seeds."""
import argparse
import os
from pathlib import Path
import sys

from .unattended_training import G,PANEL,TARGET,cli,immutable_record,input_data,read,selection_panel
from .run_released_queue import pinned_environment
from ..candidate_retention import sha_file,write_json
from ..duration_compatibility import ALIGNED_TRAINER,ORIGINAL_TRAINER,common_trainer_sources
from ..qualification_probe import allocation
from ..qualify_h100 import check_state
from ..select_reserve_checkpoint import registry


def train(root,cap,pilot_source):
    from ..train_reserve import main as trainer
    original=root/f"study-v1/10k/b-a{cap}-s42"
    gate=read(original/"training-complete.json")
    first,_=registry(original)
    if (gate["status"]!="passed" or gate["source_commit"]!=pilot_source or gate["arm"]!=f"b-a{cap}"
            or gate["teacher_revision"]!=TARGET or gate["signature_sha256"]!=sha_file(original/"run-signature.json")
            or first["warmup_steps"]!=first["joint_steps"] or first["refresh_anchors"]!=cap
            or first["source_sha256"]["train_reserve.py"]!=ORIGINAL_TRAINER):
        raise ValueError("Duration training requires the completed matched one-pass pilot")
    if sha_file(Path(__file__).parent.parent/"train_reserve.py")!=ALIGNED_TRAINER:
        raise ValueError("The two-pass trainer differs from the reviewed cursor alignment")
    directory=root/"data/screened-v1/10k"
    evidence=input_data(root,directory)
    w=evidence["training_eligibility"]["eligible_turns"]//G
    if first["joint_steps"]!=w or first["training_eligibility"]!=evidence["training_eligibility"]:
        raise ValueError("The joint phase must use exactly the original one-pass pilot's eligible source")
    run=root/f"study-v1/10k/b-a{cap}-w2-s42"
    run.mkdir(parents=True,exist_ok=True)
    device=allocation()
    args=["--purpose","study","--teacher-snapshot",str(root/"teacher-snapshot.json"),"--run-dir",str(run),
          "--rows",str(directory/"train.jsonl"),"--validation-rows",str(directory/"validation-selection.jsonl"),
          "--validation-prompts",str(PANEL),"--warmup-steps",str(2*w),"--joint-steps",str(w),"--seed","42",
          "--joint-cursor-start-step",str(w),"--accumulation",str(G),"--warmup-input","teacher_forced",
          "--refresh-anchors",str(cap)]
    for threshold in first["row_milestone"]:
        args+=["--row-milestone",str(threshold)]
    registration={"arguments":args,"source_commit":Path.cwd().name,"pilot_source":pilot_source,
                  "one_pass_receipt_sha256":sha_file(original/"training-complete.json"),
                  "validation_panel":selection_panel(directory,evidence["selection_turns"],42),
                  "joint_cursor_interval":[w*G,2*w*G],"warmup_cursor_interval":[0,2*w*G]}
    immutable_record(run/"execution-plan.json",registration)
    with cli(args+(["--resume"] if (run/"run-signature.json").exists() else [])):
        code=trainer()
    if code:
        return code
    sig,eligible=registry(run)
    if (common_trainer_sources(sig)!=common_trainer_sources(first) or sig["training_eligibility"]!=first["training_eligibility"]
            or sig["runtime"]!=first["runtime"] or sig["config"]!=first["config"]):
        raise ValueError("Completed duration arm has incompatible training code, data or architecture")
    state=check_state(run/"checkpoint.pt","b")
    if state["checkpoint_step"]!=3*w:
        raise ValueError("Incomplete two-pass pilot")
    write_json(run/"training-complete.json",dict(status="passed",arm=f"b-a{cap}-w2",teacher_revision=TARGET,
               source_commit=Path.cwd().name,plan_sha256=sha_file(run/"execution-plan.json"),signature_sha256=sha_file(run/"run-signature.json"),
               optimizer=state,checkpoint_sha256=sha_file(run/"checkpoint.pt"),allocation=device,
               study_candidates_sha256=sha_file(run/"study-candidates.json"),eligible_joint_count=len(eligible)))
    return 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--cap",type=int,choices=(8,32,128),required=True)
    p.add_argument("--pilot-source",required=True)
    a=p.parse_args()
    source=Path.cwd().resolve()
    if source.parent!=a.root.resolve()/"source-releases" or len(source.name)!=40:
        raise ValueError("Use an immutable training release")
    os.environ.update(pinned_environment(source))
    return train(a.root.resolve(),a.cap,a.pilot_source)


if __name__=="__main__":
    sys.exit(main())
