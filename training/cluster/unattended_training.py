"""Execute registered optimizer and checkpoint-selection work under an immutable release."""
import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import random
import sys

from .run_released_queue import pinned_environment, rendezvous
from ..candidate_retention import sha_file, write_json
from ..plan_training_exposure import plan

TARGET = "b968826d9c46dd6066d109eabc6255188de91218"
NATIVE = ("eagle3", "peagle", "dflash", "dspark")
PILOT = ("b-a8", "b-a32", "b-a128", "b-forced1", "b-proposal1")
G = 512
PANEL = 128


def read(path):
    return json.loads(path.read_text())


def setting(root, arm, rung="10k", seed=42):
    if rung != "10k" or arm not in (*NATIVE, *PILOT) or seed != 42:
        raise ValueError("Unregistered training arm, rung or initialization")
    directory = root / "data/screened-v1" / rung
    run = root / "study-v1" / rung / f"{arm}-s{seed}"
    return directory, run


def input_data(root, directory):
    evidence = read(directory.parent / (directory.name + "-training-inputs.json"))
    manifest = directory / "manifest.json"
    if (evidence["status"] != "passed" or evidence["target_revision"] != TARGET
            or evidence["rung"] != directory.name or sha_file(manifest) != evidence["screened_manifest_sha256"]):
        raise ValueError("Unverified screened study input")
    for name in ("train.jsonl", "validation-selection.jsonl"):
        if sha_file(directory/name) != evidence["file_sha256"][name]:
            raise ValueError("Changed screened study bytes")
    return evidence


def selection_panel(directory, total, seed):
    from ..regenerated_rows import RegeneratedRows
    rows = RegeneratedRows(directory / "validation-selection.jsonl", split="validation_selection", revision=TARGET)
    try:
        if len(rows) != total or total < PANEL:
            raise ValueError("The registered 128-turn selection panel is unavailable")
        indices = list(range(total))
        random.Random(seed).shuffle(indices)
        chosen = [rows[i] for i in indices[:PANEL]]
        groups = {row["group_id"] for row in chosen}
        if len(groups) < 2:
            raise ValueError("The fixed panel requires at least two independent groups")
        return {"seed":seed, "ids":[row["id"] for row in chosen], "group_count":len(groups),
                "source_turns":dict(Counter(row["source"] for row in chosen))}
    finally:
        rows.close()


def schedule(arm, turns, run):
    mode = "proposals" if arm == "b-proposal1" else "teacher_forced"
    cap = int(arm[3:]) if arm.startswith("b-a") else 1
    exposure = plan(turns, G, 2, 1, refresh_anchors=cap, warmup_input=mode)
    per_pass = exposure["native_steps_per_epoch"] * G
    # Each threshold corresponds to an integer number of complete seven-position proposal blocks.
    milestones = [7 * per_pass]
    return exposure, milestones


def optimizer_command(root, arm, run, directory, evidence):
    turns = evidence["training_eligibility"]["eligible_turns"]
    exposure, milestones = schedule(arm, turns, run)
    train = str(directory / "train.jsonl")
    val = str(directory / "validation-selection.jsonl")
    shared = ["--teacher-snapshot", str(root/"teacher-snapshot.json"), "--run-dir",str(run),
              "--purpose","study","--seed","42"]
    if arm in NATIVE:
        args = ["--method",arm,"--deepspec-root",str(root/"sources/deepspec"),"--train",train,"--selection",val,
                "--global-batch",str(G),"--epochs","2","--validation-prompts",str(PANEL),"--retain-selected-only",*shared]
    else:
        args = ["--rows",train,"--validation-rows",val,"--validation-prompts",str(PANEL),
                "--accumulation",str(G),"--warmup-input",exposure["b_warmup_input"],
                "--refresh-anchors",str(exposure["b_refresh_anchor_cap_per_turn"]),
                "--warmup-steps",str(exposure["b_warmup_steps"]),"--joint-steps",str(exposure["b_joint_steps"]),*shared]
        for threshold in milestones:
            args.extend(["--row-milestone",str(threshold)])
    return args, exposure


def immutable_record(path, record):
    if path.exists():
        if read(path) != record:
            raise ValueError(f"Existing run registration differs: {path}")
    else:
        write_json(path, record)


@contextmanager
def cli(arguments):
    old = sys.argv
    sys.argv = [old[0], *map(str,arguments)]
    try:
        yield
    finally:
        sys.argv = old


def train(root, arm, directory, run):
    from ..qualification_probe import allocation
    from ..qualify_h100 import check_state
    run.mkdir(parents=True, exist_ok=True)
    gpu = allocation()
    evidence = input_data(root,directory)
    args, exposure = optimizer_command(root, arm, run, directory, evidence)
    native = arm in NATIVE
    registration = {"arm":arm,"target_revision":TARGET,"source_commit":Path.cwd().name,
                    "inputs_sha256":sha_file(directory.parent/(directory.name+"-training-inputs.json")),
                    "arguments":args,"exposure":exposure}
    registration["validation_panel"] = selection_panel(directory,evidence["selection_turns"],42)
    immutable_record(run/"execution-plan.json",registration)
    if native:
        from ..train_native import main as trainer
    else:
        from ..train_reserve import main as trainer
        if (run/"run-signature.json").exists():
            args = [*args,"--resume"]
    with cli(args):
        code = trainer()
    if code:
        return code
    sigfile = run/("run.json" if native else "run-signature.json")
    signature = read(sigfile)
    checkpoint = run/("latest.pt" if native else "checkpoint.pt")
    state = check_state(checkpoint, arm if native else "b")
    if (state["checkpoint_step"] != exposure["optimizer_steps_each_method"] or
            signature["training_eligibility"] != evidence["training_eligibility"] or signature["teacher_revision"] != TARGET):
        raise ValueError("The completed training run differs from its registered optimizer steps or eligible turns")
    if native:
        record = read(run/"selected.json")
        path = run/record["candidate"]
        ownership = read(run/"candidate-records"/(path.name+".json"))
        if ownership["state"] != "validated" or sha_file(path) != ownership["sha256"]:
            raise ValueError("Selected native weights failed validation")
        selected = { "candidate":path.name, "sha256":ownership["sha256"], "selection":record }
    else:
        from ..select_reserve_checkpoint import registry
        _, eligible = registry(run)
        selected = {"study_candidates_sha256":sha_file(run/"study-candidates.json"), "eligible_joint_count":len(eligible)}
    write_json(run/"training-complete.json",
               dict(status="passed",arm=arm,teacher_revision=TARGET,source_commit=Path.cwd().name,
                    plan_sha256=sha_file(run/"execution-plan.json"), signature_sha256=sha_file(sigfile),
                    optimizer=state, checkpoint_sha256=sha_file(checkpoint), allocation=gpu, **selected))
    return 0


def selection(root, action, directory, run):
    from ..select_reserve_checkpoint import registry, selection_plan, main as select
    selection_path = directory/"validation-selection.jsonl"
    snapshot = root/"teacher-snapshot.json"
    path = run/"selection-plan.json"
    if action == "plan":
        sig, candidates = registry(run)
        immutable_record(path,selection_plan(run,sig,candidates,selection_path,snapshot))
        return 0
    if action == "select":
        args=read(path)["select_python_arguments"][2:]
        with cli(args):
            select()
        return 0
    from .run_selection_law import main as law
    with cli(["--root", root, "--run", run,"--law",action,"--selection",selection_path,
              "--teacher-snapshot",snapshot,"--plan",path,"--plan-sha256",sha_file(path),"--registered-child"]):
        return law()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("qualify","pilot","plan","greedy","stochastic","select"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--arm",required=True)
    p.add_argument("--stage",choices=("step","restart","window","native-anchors"))
    args = p.parse_args()
    root = args.root.resolve()
    src = Path.cwd().resolve()
    if src.parent != root/"source-releases" or len(src.name) != 40 or any(c not in "0123456789abcdef" for c in src.name):
        raise ValueError("Training requires an immutable source release")
    env = pinned_environment(src)
    needs_port = args.arm in NATIVE and args.action in ("pilot","qualify")
    with (rendezvous(root,env) if needs_port else nullcontext(env)) as leased:
        os.environ.update(leased)
        if args.action == "qualify":
            from ..qualify_h100 import main as qualify
            if args.arm not in (*NATIVE,"b") or args.stage is None:
                p.error("Qualification requires a registered method and stage")
            extra = ["--full-native-anchors"] if args.stage in ("step","restart") and args.arm in ("dflash","dspark") else []
            with cli([args.stage,"--method",args.arm,"--root",root,"--qualification-dir",root/"qualification/training-v2",*extra]):
                return qualify()
        directory, run = setting(root,args.arm)
        if args.action == "pilot":
            return train(root,args.arm,directory,run)
        if args.arm in NATIVE:
            p.error("Native checkpoints are selected by their native validation objectives")
        return selection(root,args.action,directory,run)


if __name__ == "__main__":
    sys.exit(main())
