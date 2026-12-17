"""Continue the existing finite worker ledger until its registered wall-clock deadline."""
import argparse
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from . import dispatch_queue as dispatch

HERE = Path(__file__).resolve()
SOURCE = HERE.parents[2]
BATCH = HERE.with_name("controller_horizon.sbatch")


def digest(path):
    return dispatch.gates.file_sha(path, dispatch.gates.file_stamp(path))


def verified(root, extension):
    if extension["root"] != str(root) or extension["source"] != str(SOURCE):
        raise ValueError("The controller extension belongs to a different release or training root")
    if SOURCE.parent != root / "source-releases" or not re.fullmatch("[a-f0-9]{40}", SOURCE.name):
        raise ValueError("Use the deployed immutable source release")
    for path in (HERE, BATCH):
        if digest(path) != extension["extension_sha256"][path.name]:
            raise ValueError("The pinned controller extension changed")
    base = dispatch.checked_plan(root, Path(extension["base_plan"]), extension["base_sha256"])
    for module in (dispatch, dispatch.gates, dispatch.job_worker):
        path = Path(module.__file__).resolve()
        if digest(path) != base["control_sha256"][path.name]:
            raise ValueError("The imported worker or dispatcher differs from the original control plan")
    return base


def eligible_legacy_tail(state):
    """Recover the newest registered original controller, including uncertain submission responses."""
    original = {int(k.split("-")[1]):v for k,v in state["submissions"].items()
                if re.fullmatch(r"controller-\d+",k)}
    if not original or 1 not in original or sorted(original) != list(range(1,max(original)+1)):
        raise ValueError("The original controller registration is incomplete")
    tail = original[max(original)]
    return tail.get("job_id") or dispatch.recover_name(tail["name"],tail["since"])


def enqueue(root, path, extension, sha, state, persist, index, dependency):
    key = f"wall-horizon-{index}"
    args = ["--partition=burst","--qos=burst",f"--time-min={extension['minimum_minutes']}",
            f"--output={root}/queue/.continuation/horizon-%j.log"]
    if dependency:
        args.append(f"--dependency=afterany:{dependency}")
    args.extend([str(BATCH),str(SOURCE),str(root),str(path),sha,str(index)])
    return dispatch.submit_once(state,persist,key,f"hph-{sha[:12]}-{index}",args)


def horizon_tick(root, path, extension, sha, plan, state, persist, index, job):
    owner = state.get("controller_horizon_sha256")
    if owner != sha:
        if owner is not None or index:
            raise ValueError("This controller does not own the wall-clock extension")
        state["controller_horizon_sha256"] = sha
        persist()
    if time.time() >= extension["expires"] or (root/"STOP").exists():
        return "closed"
    if index:
        if not job or state["submissions"].get(f"wall-horizon-{index}",{}).get("job_id") != job:
            raise ValueError("An unregistered allocation attempted to run the horizon controller")
    else:
        # Repeated arm calls always recover the original durable intent and its exact dependency.
        prior = state["submissions"].get("wall-horizon-1")
        if prior:
            result = dispatch.submit_once(state,persist,"wall-horizon-1",prior["name"],prior["argv"])
            return "armed" if result else "unconfirmed"
    tail = eligible_legacy_tail(state)
    if not tail:
        return "unconfirmed"
    status = dispatch.allocation_states({tail}).get(tail)
    if not status:
        return "unconfirmed"
    # Original and extension controllers share the same ledger and worker submission keys.
    # When a later original window still owns dispatch, park the extension behind it.
    if status == "live":
        return successor(root,path,extension,sha,state,persist,index,tail,"handoff")
    if not index:
        return successor(root,path,extension,sha,state,persist,index,None,"armed")
    result = dispatch.advance(root,plan,extension["base_sha256"],state,persist)
    if result == "waiting" and index < extension["max_starts"]:
        return successor(root,path,extension,sha,state,persist,index,job,"waiting")
    return result


def successor(root,path,extension,sha,state,persist,index,predecessor,outcome):
    if index >= extension["max_starts"]:
        return "limit"
    key = f"wall-horizon-{index+1}"
    existing = state["submissions"].get(key)
    if existing:
        job = dispatch.submit_once(state,persist,key,existing["name"],existing["argv"])
    else:
        job = enqueue(root,path,extension,sha,state,persist,index+1,predecessor)
    return outcome if job else "unconfirmed"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("plan","arm","watch"))
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--extension",required=True,type=Path)
    p.add_argument("--base-plan",type=Path)
    p.add_argument("--base-sha256")
    p.add_argument("--sha256")
    p.add_argument("--hours",type=int)
    p.add_argument("--minimum-minutes",type=int)
    p.add_argument("--index",type=int)
    args=p.parse_args()
    root,path=args.root.resolve(),args.extension.resolve()
    if args.action=="plan":
        if not args.base_plan or not args.hours or args.hours < 1 or not args.minimum_minutes or not 10 <= args.minimum_minutes <= 720:
            p.error("Give the original plan and a positive wall-clock horizon with a 10–720 minute controller minimum")
        base=dispatch.checked_plan(root,args.base_plan.resolve(),args.base_sha256)
        with dispatch.ledger(root,args.base_sha256) as (state,persist):
            first = state["submissions"]["controller-1"]["created"]
        # Even repeated ten-minute allocations with a three-minute advance signal have a finite ceiling.
        extension={"root":str(root),"source":str(SOURCE),"base_plan":str(args.base_plan.resolve()),"base_sha256":args.base_sha256,
                   "started":first,"expires":first+args.hours*3600,"minimum_minutes":args.minimum_minutes,
                   "max_starts":base["controller_windows"]+math.ceil(args.hours*60/7)+1,
                   "extension_sha256":{p.name:digest(p) for p in (HERE,BATCH)}}
        verified(root,extension)
        if path.exists() and dispatch.gates.read(path)!=extension:
            raise ValueError("The registered extension differs from this request")
        if not path.exists():
            dispatch.job_worker.publish(path,extension)
        print(digest(path))
        return 0
    if not args.sha256 or digest(path)!=args.sha256:
        raise ValueError("The registered extension file changed")
    extension=dispatch.gates.read(path)
    base=verified(root,extension)
    index=args.index if args.action=="watch" else 0
    if args.action=="watch" and (index is None or not 1 <= index <= extension["max_starts"]):
        p.error("Supply the registered controller ordinal")
    stop=[]
    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig,lambda signo, frame:stop.append(signo))
    while not stop:
        try:
            verified(root,extension)
            with dispatch.ledger(root,extension["base_sha256"]) as (state,persist):
                result=horizon_tick(root,path,extension,args.sha256,base,state,persist,index,os.getenv("SLURM_JOB_ID"))
            if (args.action=="arm" and result=="unconfirmed"):
                print("Unconfirmed original controller or submission; rerun arm to reconcile its durable intent",flush=True)
                return 75
            if args.action=="arm" or result not in ("waiting","unconfirmed"):
                print(result,flush=True)
                return 0
        except (RuntimeError,subprocess.TimeoutExpired) as exc:
            if args.action=="arm":
                raise
            print("SCHEDULER_RETRY",str(exc),flush=True)
        if not stop:
            time.sleep(60)
    return 0


if __name__=="__main__":
    sys.exit(main())
