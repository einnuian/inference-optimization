"""Renew registered CPU and GPU worker slots until the published queue drains."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from . import dispatch_queue as d


HERE = Path(__file__).resolve()
SOURCE = HERE.parents[2]
BATCH = HERE.with_name("completion_controller.sbatch")
RETRIES = 3
KEY = "completion-controller"


def digest(path):
    return d.gates.file_sha(path, d.gates.file_stamp(path))


def policy_sources():
    paths = [HERE, BATCH, Path(d.__file__), Path(d.gates.__file__), Path(d.job_worker.__file__)]
    return {p.name:digest(p) for p in paths}


def expand_pool(base, policy):
    jobs = policy["gpu_pool"]
    if (not d.gates.valid_sha(policy["previous_policy_sha256"]) or policy["gpu_minimum_minutes"] not in (60, 720)
            or set(jobs) != {"short", "burst", "short2", "burst2"}
            or any(not isinstance(job, str) or not re.fullmatch("[0-9]+", job) for job in jobs.values())
            or len(set(jobs.values())) != 4):
        raise ValueError("Register the prior policy, four distinct GPU jobs and a one-hour or 12-hour minimum")
    slots = {slot["name"]: dict(slot) for slot in base["slots"]}
    if set(slots) != {"short", "burst", "cpu"}:
        raise ValueError("The base plan must contain short, burst and CPU slots")
    for partition, qos in (("short", "h012"), ("burst", "burst")):
        first = slots[partition]
        if first["lane"] != "gpu" or first["partition"] != partition:
            raise ValueError("The base GPU slot has the wrong partition")
        first["qos"] = qos
        second = partition + "2"
        slots[second] = dict(first, name=second, original=jobs[second])
    return {**base, "slots": list(slots.values())}


def verify(root, policy):
    if (SOURCE.parent != root/"source-releases" or not re.fullmatch("[0-9a-f]{40}",SOURCE.name)
            or policy["source"] != str(SOURCE) or policy["root"] != str(root) or policy["sources"] != policy_sources()):
        raise ValueError("Controller source or deployment identity differs from the registered policy")
    base = d.checked_plan(root,Path(policy["base_plan"]),policy["base_sha256"])
    for name in ("job_worker.py","queue_dependencies.py"):
        if policy["sources"][name] != base["control_sha256"][name]:
            raise ValueError("The completion controller requires the original worker protocol")
    legacy_path=Path(policy["legacy_extension"])
    if digest(legacy_path)!=policy["legacy_sha256"]:
        raise ValueError("The original horizon registration changed")
    legacy=d.gates.read(legacy_path)
    if legacy["base_sha256"]!=policy["base_sha256"] or legacy["base_plan"]!=policy["base_plan"]:
        raise ValueError("Original horizon and base registration disagree")
    minimum=policy["gpu_minimum_minutes"]
    if type(minimum) is not int or not 60 <= minimum <= 720 or policy["fault_threshold"] != RETRIES:
        raise ValueError("Unrecognized worker admission or retry policy")
    return expand_pool(base, policy) if "gpu_pool" in policy else base


def quiescent(state,policy):
    if state.get("controller_horizon_sha256")!=policy["legacy_sha256"]:
        raise ValueError("The queue belongs to another legacy controller")
    records=[r for k,r in state["submissions"].items() if re.fullmatch(r"(?:controller|wall-horizon)-\d+",k)]
    ids={r.get("job_id") for r in records}
    if not ids or None in ids:
        raise ValueError("Unconfirmed legacy controller registration")
    confirmed=d.allocation_states(ids)
    if any(confirmed.get(job)!="terminal" for job in ids):
        raise ValueError("Wait for all original CPU controllers to finish before adoption")
    names=(f"hpq-{policy['base_sha256'][:12]}-controller-",f"hph-{policy['legacy_sha256'][:12]}-")
    if any(line.startswith(names) for line in d.command("squeue","--me","-h","-o","%j").splitlines()):
        raise ValueError("A legacy controller is still visible in Slurm")


def controller_prefix(policy, sha):
    return KEY + "-" + sha[:12] if "gpu_pool" in policy else KEY


def register(root,path,sha,state,persist,index,previous=None,prefix=KEY):
    cmd=[f"--output={root}/queue/.continuation/completion-%j.log"]
    cmd.append("--hold" if index==1 else f"--dependency=afterany:{previous}")
    cmd.extend([str(BATCH),str(SOURCE),str(root),str(path),sha,str(index)])
    key=f"{prefix}-{index}"
    return d.submit_once(state,persist,key,f"hpcq-{sha[:12]}-{index}",cmd)


def check_expansion(state, policy, base):
    if state.get("completion_controller_sha256") != policy["previous_policy_sha256"] or state.get("completion_status"):
        raise ValueError("Only the active registered predecessor may transfer this queue")
    jobs = policy["gpu_pool"]
    previous_sha = policy["previous_policy_sha256"]
    predecessor = state["submissions"].get(f"{KEY}-{previous_sha[:12]}-1")
    previous_pool = None
    if predecessor:
        # The registered predecessor supplies the original IDs of slots with no replacements.
        previous_path = Path(predecessor["argv"][-3])
        if digest(previous_path) != previous_sha:
            raise ValueError("The registered predecessor policy changed before handoff")
        previous_pool = d.gates.read(previous_path)["gpu_pool"]
    for slot in base["slots"]:
        if slot["lane"] != "gpu":
            continue
        name = slot["name"]
        keys = d.registered_slot_keys(state, name)
        if name in ("short2", "burst2") and keys and previous_pool is None:
            raise ValueError("The additional worker slot already has an independent registration")
        original = previous_pool[name] if previous_pool is not None else slot["original"]
        current = state["submissions"][keys[-1]].get("job_id") if keys else original
        if current != jobs[name]:
            raise ValueError(f"The registered {name} worker changed before handoff")
    live = dict(line.split("|", 1) for line in d.command("squeue", "--me", "-h", "-o", "%i|%P").splitlines())
    if any(live.get(job) != name.rstrip("2") for name, job in jobs.items()):
        raise ValueError("Slurm must confirm all four owned GPU jobs in their registered partitions")


def adopt(root,path,policy,sha,base=None):
    expanded = "gpu_pool" in policy
    prefix = controller_prefix(policy, sha)
    with d.ledger(root,policy["base_sha256"]) as (state,persist):
        owner=state.get("completion_controller_sha256")
        if expanded:
            if owner != sha:
                check_expansion(state, policy, base)
            elif state.get("completion_status"):
                return
        else:
            if owner is not None and owner!=sha:
                raise ValueError("Another completion policy owns this queue")
            quiescent(state,policy)
        if not expanded and owner is None:
            # Preserve worker submission keys and ordinals, including pending grants.
            for slot in ("short","burst","cpu"):
                keys=d.registered_slot_keys(state,slot)
                if keys and not state["submissions"][keys[-1]].get("job_id"):
                    raise ValueError("Reconcile uncertain worker registration before adoption")
            state.update(completion_controller_sha256=sha,completion_health={})
            persist()
        job=register(root,path,sha,state,persist,1,prefix=prefix)
        if job is None:
            raise RuntimeError("Reconcile the first held controller submission before proceeding")
        next_job=register(root,path,sha,state,persist,2,job,prefix=prefix)
        actual=json.loads((root/"queue/.continuation/ledger.json").read_bytes())
        if not next_job or actual["submissions"][prefix+"-1"].get("job_id")!=job or actual["submissions"][prefix+"-2"].get("job_id")!=next_job:
            raise RuntimeError("The first controller is not durably registered")
        if expanded and owner != sha:
            state["completion_controller_sha256"] = sha
            persist()
    # The first controller is held until all writes complete. Later jobs use afterany.
    if expanded:
        rows=d.command("squeue","--me","-h","--name",f"hpcq-{sha[:12]}-1","-o","%i|%T|%r").splitlines()
        held=f"{job}|PENDING|JobHeldUser" in rows
    else:
        held=d.command("squeue","--me","-h","-j",job,"-o","%T|%r")=="PENDING|JobHeldUser"
    if held:
        d.command("scontrol","release",job)
    print("registered",job,flush=True)


def worker_started(root, name, job):
    # Standard stdout is written before the verified child starts. Inspect only the
    # most recent terminal allocation, outside the training or generation data.
    log=root/"queue/.continuation"/f"{name}-{job}.log"
    if not log.is_file():
        return False
    with log.open(errors="replace") as stream:
        return any(line.startswith("START_WORK ") for line in stream)


def job_outcome(job):
    data=d.command("sacct","-X","-n","-P","-j",job,"-o","JobIDRaw,State,ExitCode")
    for row in data.splitlines():
        fields=row.split("|")
        if len(fields)>=3 and fields[0]==job:
            return fields[1].split()[0].rstrip("+"),fields[2]
    return None,None


def terminal_summary(root,plan):
    queue=root/"queue"
    missing=[name for name in plan["terminal_units"] if not (queue/(name+".finished.json")).is_file()]
    verified={}
    predecessors=set()
    failures=set()
    for path in sorted(queue.glob("*.finished.json")):
        name=path.name.removesuffix(".finished.json")
        try:
            unit=d.gates.read(path)
            result=d.gates.read(queue/(name+".result.json"))
            if (unit["id"]!=name or unit.get("reviewer")!="gpt-6.2-astra" or unit.get("review_status")!="passed"
                    or result.get("state")!="complete" or type(result.get("exit_code")) is not int
                    or result["exit_code"]!=0 or result.get("id")!=name or result.get("request")!=unit
                    or result.get("request_sha256")!=d.gates.request_digest(unit)):
                raise ValueError("Unverified terminal receipt")
            verified[name]=(unit,result)
            predecessors.update(edge["id"] for edge in unit.get("requires_units",[]))
        except (OSError,ValueError,KeyError,TypeError,AttributeError):
            failures.add(name)
    leaves=(set(verified)-predecessors) | (set(plan["terminal_units"]) & set(verified))
    for name in sorted(leaves):
        unit,result=verified[name]
        try:
            outputs=d.gates.file_evidence(root,unit.get("produces",[]),must_exist=True,capture=True)
            if outputs!=result.get("outputs",{}):
                failures.add(name)
        except (OSError,ValueError,KeyError,TypeError,AttributeError):
            failures.add(name)
    return {"state":"needs_attention" if failures or missing else "complete",
            "failed_or_unverified":sorted(failures),"missing_terminal":missing}



def make_guard(root,health,persist):
    def guard(slots,current,states,ready,busy):
        unknown=[]
        for slot in slots:
            name,lane=slot["name"],slot["lane"]
            job=current[name]
            if not job:
                continue
            if states.get(job) is None:
                unknown.append(job)
                continue
            if states[job]!="terminal" or health.get(name,{}).get("last")==job:
                continue
            prior=health.get(name,{})
            scheduler,exit_code=job_outcome(job)
            if scheduler is None:
                unknown.append(job)
                continue
            started=worker_started(root,name,job)
            failures=prior.get("failures",0)
            fault=scheduler in ("OUT_OF_MEMORY","BOOT_FAIL","NODE_FAIL")
            no_claim=not started and ready[lane] and scheduler in ("FAILED","TIMEOUT","COMPLETED")
            if fault or no_claim:
                failures+=1
            else:
                # A 75 from a started unit preserves its checkpoints, including long
                # validations and preemption before the first complete optimizer step.
                failures=0
            health[name]={"last":job,"outcome":scheduler,"exit_code":exit_code,
                          "started_work":started,"failures":failures}
            persist()
            if failures>=RETRIES:
                health["failure"]={"slot":name,"job":job,"reason":"repeated infrastructure failures or no work started"}
                persist()
                return "needs_attention"
        # A missing Slurm record can briefly occur between squeue and sacct.
        # Do not replace a worker or declare the queue complete while its ID is unconfirmed.
        unknown_polls={job:health.get("unknown_worker_polls",{}).get(job,0)+1 for job in unknown}
        if unknown_polls != health.get("unknown_worker_polls",{}):
            health["unknown_worker_polls"]=unknown_polls
            persist()
        if unknown_polls:
            overdue=sorted(job for job,count in unknown_polls.items() if count>=RETRIES)
            if overdue:
                health["failure"]={"reason":"Slurm cannot confirm the registered worker allocation or outcome","job_ids":overdue}
                persist()
                return "needs_attention"
            return "accounting_pending"
        if not any(ready.values()) and not any(busy.values()) and not any(v=="live" for v in states.values()):
            pending=sorted(p.name for pat in ("*.ready.json","*.active.json") for p in (root/"queue").glob(pat))
            if not pending:
                return "drained"
            strikes=health.get("no_runnable_polls",0)+1 if health.get("waiting_units")==pending else 1
            health.update(no_runnable_polls=strikes,waiting_units=pending)
            persist()
            if strikes>=RETRIES:
                health["failure"]={"reason":"no runnable work or live worker","remaining":pending}
                persist()
                return "needs_attention"
        elif health.pop("waiting_units",None) is not None:
            health.pop("no_runnable_polls",None)
            persist()
    return guard


def finish(root,state,outcome,detail,persist):
    result={"state":outcome,"recorded_at":time.time(),"detail":detail}
    state["completion_status"]=result
    persist()
    return outcome


def tick(root,path,policy,sha,base,ordinal,job):
    with d.ledger(root,policy["base_sha256"]) as (state,persist):
        if state.get("completion_controller_sha256")!=sha:
            raise ValueError("This controller does not own the completion policy")
        prefix=controller_prefix(policy,sha)
        rec=state["submissions"].get(f"{prefix}-{ordinal}",{})
        if not job or rec.get("job_id")!=job:
            raise ValueError("Unregistered controller allocation")
        status=state.get("completion_status")
        if status:
            return status["state"]
        if (root/"STOP").exists():
            return finish(root,state,"stopped",{"reason":"operator STOP file"},persist)
        # An afterany successor cannot run while its predecessor owns the ledger.
        # Keep one successor armed before visiting potentially large dependency graphs.
        next_job=register(root,path,sha,state,persist,ordinal+1,job,prefix=prefix)
        health=state["completion_health"]
        uncertain=[k for k,v in state["submissions"].items() if not v.get("job_id")]
        if uncertain:
            for key in uncertain:
                r=state["submissions"][key]
                d.submit_once(state,persist,key,r["name"],r["argv"])
            uncertain=sorted(k for k in uncertain if not state["submissions"][k].get("job_id"))
        if uncertain:
            n=health.get("uncertain_polls",0)+1 if uncertain==health.get("uncertain_keys") else 1
            health.update(uncertain_keys=uncertain,uncertain_polls=n)
            persist()
            if n>=RETRIES:
                return finish(root,state,"needs_attention",{"unconfirmed_scheduler_submissions":uncertain},persist)
            return "waiting"
        if not next_job:
            return "waiting"
        delay=make_guard(root,health,persist)
        settings=d.advance(root,base,policy["base_sha256"],state,persist,completion_guard=delay,
                           gpu_minimum_minutes=policy["gpu_minimum_minutes"], fixed_gpu_minimum="gpu_pool" in policy)
        if settings=="drained":
            summary=terminal_summary(root,base)
            return finish(root,state,summary["state"],summary,persist)
        if settings=="needs_attention":
            return finish(root,state,settings,health.get("failure",{}),persist)
        if settings=="stopped":
            return finish(root,state,settings,{"reason":"operator STOP file"},persist)
        return "waiting"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("plan","arm","watch"))
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--policy",required=True,type=Path)
    p.add_argument("--sha256")
    p.add_argument("--base-plan",type=Path)
    p.add_argument("--base-sha256")
    p.add_argument("--legacy-extension",type=Path)
    p.add_argument("--legacy-sha256")
    p.add_argument("--ordinal",type=int)
    p.add_argument("--gpu-minimum-minutes",type=int,default=60)
    p.add_argument("--previous-policy-sha256")
    p.add_argument("--gpu-pool", nargs=4, metavar=("SHORT", "BURST", "SHORT2", "BURST2"))
    args=p.parse_args()
    root,path=args.root.resolve(),args.policy.resolve()
    if args.action=="plan":
        if not args.base_plan or not args.legacy_extension or not args.base_sha256 or not args.legacy_sha256:
            p.error("Supply the pinned base plan and original horizon registration")
        value={"source":str(SOURCE),"root":str(root),"sources":policy_sources(),
               "base_plan":str(args.base_plan.resolve()),"base_sha256":args.base_sha256,
               "legacy_extension":str(args.legacy_extension.resolve()),"legacy_sha256":args.legacy_sha256,
               "gpu_minimum_minutes":args.gpu_minimum_minutes,"fault_threshold":RETRIES}
        if args.gpu_pool or args.previous_policy_sha256:
            if not args.gpu_pool or not args.previous_policy_sha256:
                p.error("Supply both the four current GPU job IDs and the previous policy digest")
            value.update(previous_policy_sha256=args.previous_policy_sha256,
                         gpu_pool=dict(zip(("short", "burst", "short2", "burst2"), args.gpu_pool)))
        verify(root,value)
        if path.exists() and d.gates.read(path)!=value:
            raise ValueError("The completion policy already has a different identity")
        if not path.exists():
            d.job_worker.publish(path,value)
        print(digest(path))
        return 0
    if not args.sha256 or digest(path)!=args.sha256:
        raise ValueError("Completion policy digest mismatch")
    policy=d.gates.read(path)
    base=verify(root,policy)
    if args.action=="arm":
        adopt(root,path,policy,args.sha256,base)
        return 0
    if not args.ordinal or args.ordinal<1:
        p.error("Use the registered positive controller ordinal")
    job=os.getenv("SLURM_JOB_ID")
    stopped=[]
    for sig in (signal.SIGUSR1,signal.SIGTERM):
        signal.signal(sig,lambda signo,frame:stopped.append(signo))
    errors=0
    while not stopped:
        try:
            verify(root,policy)
            result=tick(root,path,policy,args.sha256,base,args.ordinal,job)
            errors=0
            if result!="waiting":
                print(result,flush=True)
                return 0
        except (RuntimeError,subprocess.TimeoutExpired,OSError,ValueError,KeyError) as exc:
            errors+=1
            print("CONTROLLER_ERROR",str(exc),flush=True)
            if errors>=RETRIES:
                with d.ledger(root,policy["base_sha256"]) as (state,persist):
                    if (state.get("completion_controller_sha256")!=args.sha256 or
                            state["submissions"].get(f"{controller_prefix(policy,args.sha256)}-{args.ordinal}",{}).get("job_id")!=job):
                        raise
                    finish(root,state,"needs_attention",{"controller":job,"error":str(exc)},persist)
                return 1
        if not stopped:
            time.sleep(60)
    return 0


if __name__=="__main__":
    sys.exit(main())
