"""Measure one fixed validation law on one GPU, preserving prior interrupted attempts."""
import argparse
import fcntl
from importlib.metadata import version
import os
from pathlib import Path
import re
import signal
import sys
import time

from .run_released_queue import pinned_environment, run_child, terminate
from ..candidate_retention import sha_file, sync_dir, write_json
from ..measure_reserve_candidates import evaluation_sources
from ..select_reserve_checkpoint import LAWS, checked_panel, read, registry, selection_plan


def one_attempt(output, identity, job, execute, verify, stop):
    ready = output / "completed-law.json"
    marker = output / "attempt-identity.json"
    if ready.exists():
        previous = read(ready)
        if (previous.get("status") != "passed" or previous.get("identity") != identity or not marker.is_file()
                or read(marker)["identity"] != identity or previous["evidence"] != verify(read(marker)["job_id"])):
            raise ValueError("An existing completed law differs from the current inputs or its verified raw evidence")
        return 0
    if output.exists():
        try:
            launch = read(marker) if marker.is_file() else {}
        except (OSError,ValueError):
            launch = {}
        if launch.get("identity") == identity and (output / "summary.json").is_file():
            try:
                evidence = verify(launch["job_id"])
            except (KeyError,ValueError,OSError):
                pass
            else:
                write_json(ready,{"status":"passed","identity":identity,"evidence":evidence})
                return 0
        attempts = output.parent / "selection-attempts"
        attempts.mkdir(exist_ok=True)
        archived = attempts / f"{output.name}-{time.time_ns()}"
        output.rename(archived)
        sync_dir(attempts)
        sync_dir(output.parent)
    if stop["signal"]:
        return 75
    output.mkdir()
    write_json(marker,{"identity":identity,"job_id":job})
    code = execute()
    if code:
        return code
    evidence = verify(job)
    write_json(ready,{"status":"passed","identity":identity,"evidence":evidence})
    return 75 if stop["signal"] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","run","selection","teacher-snapshot","plan"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--law",choices=LAWS,required=True)
    parser.add_argument("--plan-sha256",required=True)
    parser.add_argument("--registered-child", action="store_true", help="Execute the reviewed CPU plan through a fixed child command")
    args = parser.parse_args()
    root, study, export, teacher, plan_file = (p.resolve() for p in
        (args.root,args.run,args.selection,args.teacher_snapshot,args.plan))
    source = Path.cwd().resolve()
    if source.parent != root / "source-releases" or not re.fullmatch("[0-9a-f]{40}",source.name):
        raise ValueError("Use an immutable full-commit deployment for the law panel")
    if teacher != root / "teacher-snapshot.json":
        raise ValueError("Use the globally verified teacher snapshot in the training root")
    env = pinned_environment(source)
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        raise ValueError("The measurement requires an allocated Slurm worker")
    state = {"signal":None,"child":None}
    def stopping(signum,frame):
        state["signal"] = signum
        terminate(state["child"])
    for sig in (signal.SIGUSR1,signal.SIGTERM):
        signal.signal(sig,stopping)
    output = study / ("selection-"+args.law)
    with (study / ("."+output.name+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        lease = [lock.fileno()]
        if "HPML_WORK_LEASE_FD" in env:
            lease.append(int(env["HPML_WORK_LEASE_FD"]))
        signature, candidates = registry(study)
        if sha_file(plan_file) != args.plan_sha256:
            raise ValueError("The CPU plan has changed since registration")
        registered = read(plan_file)
        python = Path(registered["evaluation_python"])
        plan = selection_plan(study,signature,candidates,export,teacher,python)
        if registered != plan:
            raise ValueError("The stored CPU plan differs from the corpus, runtime arguments or registered weights")
        if (Path(sys.prefix).resolve() != python.parent.parent.resolve() or
                {k:version(k) for k in ("torch","transformers")} != plan["evaluation_runtime"]):
            raise ValueError("Use the frozen Experiment 2 interpreter and the study's Torch and Transformers versions")
        acquisition_path = root / "teacher-acquisition.json"
        acquired, snapshot = read(acquisition_path),read(teacher)
        if (acquired["status"] != "passed" or acquired["revision"] != plan["teacher_revision"]
                or acquired["snapshot"] != snapshot["path"] or not snapshot["verified_sha256"]
                or acquired["verified_files"] != len(snapshot["verified_sha256"])):
            raise ValueError("The frozen teacher acquisition is incomplete or inconsistent")
        command = [str(python),*plan["python_arguments"][LAWS.index(args.law)]]
        if args.registered_child:
            command = [str(python), "-m", "training.cluster.planned_selection_child",
                       "--plan", str(plan_file), "--law", args.law]
        import torch
        runtime = {"torch":str(torch.__version__),"cuda_runtime":torch.version.cuda,"transformers":version("transformers")}
        training = source / "training"
        infrastructure = {Path(__file__),training/"select_reserve_checkpoint.py",training/"candidate_retention.py",
                          training/"cluster/run_released_queue.py",training/"study_candidates.py"}
        for name in signature["source_sha256"]:
            if Path(name).name != name:
                raise ValueError("Unexpected training source path")
            infrastructure.add(training/name)
        identity = {"law":args.law,"source_commit":source.name,"plan_sha256":sha_file(plan_file),
                    "run_signature_sha256":plan["signature_sha256"],"registry_sha256":plan["registry_sha256"],
                    "selection_sha256":plan["selection_sha256"],"teacher_snapshot_sha256":plan["teacher_snapshot_sha256"],
                    "teacher_revision":plan["teacher_revision"],"acquisition_sha256":sha_file(acquisition_path),
                    "checkpoint_sha256":plan["checkpoint_sha256"],
                    "execution_sources":evaluation_sources(),"runtime":runtime,"python_prefix":sys.prefix,
                    "driver_sources":{str(p.relative_to(source)):sha_file(p) for p in infrastructure},
                    "argv":command}
        def verified(original_job):
            run = read(output/"run.json")
            if (run["job_id"] != original_job or run["evaluation_source_sha256"] != identity["execution_sources"]
                    or any(run[k] != v for k,v in runtime.items()) or run["repetitions"] != plan["repetitions_per_law"]
                    or run["candidate_order"] != plan["candidate_order"] or run["warmup_turns_per_candidate_repeat"] != 2):
                raise ValueError("Law evidence differs from its reviewed executable, environment or rotation plan")
            _, evidence = checked_panel([output],signature,candidates,export,required_laws=(args.law,))
            return evidence[args.law]
        return one_attempt(output,identity,job,lambda:run_child(command,env,lease,state),verified,state)


if __name__ == "__main__":
    sys.exit(main())
