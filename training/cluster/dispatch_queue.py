"""Dispatch a finite set of reviewed workers while preserving the original Slurm requests."""
import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

if __package__:
    from . import job_worker, queue_dependencies as gates
else:
    import job_worker
    import queue_dependencies as gates


TERMINAL = {"BOOT_FAIL","CANCELLED","COMPLETED","DEADLINE","FAILED","NODE_FAIL","OUT_OF_MEMORY",
            "PREEMPTED","REVOKED","SPECIAL_EXIT","TIMEOUT"}
CONTROL = ("dispatch_queue.py","dispatch_cpu.sbatch","cpu_worker.sbatch","h100_worker.sbatch",
           "job_worker.py","queue_dependencies.py","bootstrap_teacher.py")


def checked_plan(root, path, expected):
    if not gates.valid_sha(expected) or gates.file_sha(path, gates.file_stamp(path)) != expected:
        raise ValueError("Unrecognized continuation plan SHA-256")
    plan = gates.read(path)
    if plan["root"] != str(root) or set(plan["control_sha256"]) != set(CONTROL):
        raise ValueError("The plan is for another deployment")
    for name, sha in plan["control_sha256"].items():
        p = root/"control"/name
        if gates.file_sha(p,gates.file_stamp(p)) != sha:
            raise ValueError(f"Registered control source changed: {name}")
    return plan


def command(*args):
    result = subprocess.run(list(args), text=True, capture_output=True, timeout=60)
    if result.returncode:
        raise RuntimeError(f"{args[0]} returned {result.returncode}: {result.stderr.strip()}")
    return result.stdout.strip()


def allocation_states(job_ids):
    active = {line.split("|")[0] for line in command("squeue","--me","-h","-o","%i|%T").splitlines()}
    states = {job:"live" for job in job_ids & active}
    missing = job_ids - active
    if missing:
        accounting = command("sacct","-X","-n","-P","-j",",".join(sorted(missing)),"-o","JobIDRaw,State")
        for row in accounting.splitlines():
            job, state = row.split("|")[:2]
            if job in missing:
                states[job] = "terminal" if state.split()[0].rstrip("+") in TERMINAL else "live"
    # An ID absent from both indexes remains unresolved until Slurm reports its outcome.
    return states


@contextmanager
def ledger(root, sha):
    directory = root/"queue"/".continuation"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/"dispatch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path = directory/"ledger.json"
        state = json.loads(path.read_bytes()) if path.exists() else {"plan_sha256":sha,"submissions":{}}
        if state["plan_sha256"] != sha:
            raise ValueError("Another finite dispatch plan already owns this queue")
        yield state, lambda:job_worker.publish(path,state)


def recover_name(name, since):
    visible = command("squeue","--me","-h","--name",name,"-o","%i").splitlines()
    history = command("sacct","-X","-n","-P","--user",os.environ["USER"],"--name",name,
                      "--starttime",since,"-o","JobIDRaw,JobName%100").splitlines()
    ids = {x.strip() for x in visible if x.strip().isdigit()}
    for line in history:
        fields = line.split("|")
        if len(fields)>1 and fields[0].isdigit() and fields[1] == name:
            ids.add(fields[0])
    if len(ids)>1:
        raise ValueError("Multiple submissions share an expected unique job name")
    return next(iter(ids),None)


def submit_once(state, persist, key, name, args):
    record = state["submissions"].get(key)
    if record:
        if record["argv"] != args or record["name"] != name:
            raise ValueError("Submission key changed since the durable intent")
        if record.get("job_id"):
            return record["job_id"]
        job = recover_name(name,record["since"])
        if job:
            record.update(job_id=job,status="recovered")
            persist()
        return job
    record = {"name":name,"status":"intent","since":datetime.now().strftime("%Y-%m-%d"),
              "created":time.time(),"argv":args}
    state["submissions"][key] = record
    persist()
    try:
        raw = command("sbatch","--parsable",f"--job-name={name}",*args)
        job = raw.split(";",1)[0]
        if not job.isdigit():
            raise RuntimeError(f"Unrecognized sbatch result: {raw}")
    except (OSError,RuntimeError,subprocess.TimeoutExpired) as exc:
        record.update(status="unconfirmed",error=str(exc))
        persist()
        return None
    record.update(status="submitted",job_id=job)
    persist()
    print("SUBMITTED",key,job,flush=True)
    return job


def demand(queue, gpu_slots=2):
    """Count actionable leaves, excluding unavailable space and pending external decisions."""
    ready, busy, minimum = Counter(), {"cpu":set(),"gpu":set()},Counter()
    reserved = 0
    for lane in ("cpu","gpu"):
        for stem in job_worker.ordered_units(queue,lane):
            with (queue/(stem+".lock")).open("a") as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    attempts=sorted((queue/(stem+".attempts")).glob("*.json"))
                    if attempts and (queue/(stem+".active.json")).is_file():
                        busy[lane].add(str(gates.read(attempts[-1]).get("job_id")))
                    continue
                active,pending=(queue/(stem+s) for s in (".active.json",".ready.json"))
                path = active if active.is_file() else pending
                if not path.is_file():
                    continue
                try:
                    req=gates.read(path)
                    if active.exists() and not any((queue/(stem+".attempts")).glob("*.json")):
                        continue
                    if req.get("id") != stem or not gates.valid_id(stem):
                        raise ValueError("Invalid unit identity")
                    if not gates.prerequisites(queue,req):
                        continue
                    required=gates.required_seconds(queue.parent,req)
                    if required is None:
                        continue
                    amount=req.get("min_free_bytes",0)
                    if type(amount) is not int or amount < 0:
                        raise ValueError("min_free_bytes must be a nonnegative integer")
                    if not gates.reserve_storage(queue,stem,amount+reserved,inspect_only=True):
                        continue
                except (ValueError,TypeError,KeyError,IndexError,AttributeError) as exc:
                    # Retire proven invalid dependencies without allocating a GPU or launching user code.
                    try:
                        job_worker._execute(queue,stem,lock,[None],[None],gate_error=str(exc))
                    except (ValueError,TypeError,KeyError,AttributeError) as error:
                        job_worker.quarantine(queue,stem,error)
                    continue
                if ready[lane] < (gpu_slots if lane=="gpu" else 1):
                    reserved += amount
                    ready[lane] += 1
                    minimum[lane]=max(minimum[lane],required)
    return ready,busy,minimum


def registered_slot_keys(state, name):
    prefix = name + "-"
    ordinals = sorted(int(k[len(prefix):]) for k in state["submissions"]
                      if k.startswith(prefix) and k[len(prefix):].isdigit())
    if ordinals != list(range(1, len(ordinals) + 1)):
        raise ValueError(f"Worker slot {name} has a missing or duplicate ordinal")
    return [prefix + str(i) for i in ordinals]


def advance(root, plan, sha, state, persist, *, completion_guard=None, gpu_minimum_minutes=60, fixed_gpu_minimum=False):
    if (root/"STOP").exists():
        return "stopped"
    terminal = plan["terminal_units"]
    if terminal and all((root/"queue"/(name+".finished.json")).is_file() for name in terminal):
        if not any((root/"queue").glob("*.ready.json")) and not any((root/"queue").glob("*.active.json")):
            return "drained"
    slots = plan["slots"]
    current,count = {},{}
    for slot in slots:
        existing = registered_slot_keys(state,slot["name"])
        count[slot["name"]] = len(existing)
        if existing:
            k = existing[-1]
            rec = state["submissions"][k]
            current[slot["name"]] = submit_once(state,persist,k,rec["name"],rec["argv"])
        else:
            current[slot["name"]] = slot["original"]
    states=allocation_states({job for job in current.values() if job})
    available=Counter()
    ready,busy,minimum=demand(root/"queue", sum(slot["lane"] == "gpu" for slot in slots))
    for slot in slots:
        name,lane=slot["name"],slot["lane"]
        job=current[name]
        if job and states.get(job)!="terminal":
            start=root/"control/worker-starts"/f"{job}-{lane}.json"
            if job in busy[lane] and not start.exists():
                raise ValueError(f"Job {job} claimed work without an upgraded worker-start receipt")
            if start.exists():
                observed=gates.read(start)
                expected={k:plan["control_sha256"][k] for k in ("job_worker.py","queue_dependencies.py")}
                if (observed["job_id"],observed["lane"],observed["source_sha256"])!=(job,lane,expected):
                    raise ValueError(f"Worker {job} started with a different control release")
            if job not in busy[lane]:
                available[lane]+=1
    if completion_guard is not None:
        outcome = completion_guard(slots,current,states,ready,busy)
        if outcome:
            return outcome
    for slot in slots:
        name,lane=slot["name"],slot["lane"]
        job,n=current[name],count[name]
        if ((completion_guard is None and n>=slot["replacements"]) or (job and states.get(job)!="terminal") or
                (n and not job) or ready[lane]<=available[lane]):
            continue
        key=f"{name}-{n+1}"
        script="cpu_worker.sbatch" if lane=="cpu" else "h100_worker.sbatch"
        cmd=[f"--partition={slot['partition']}",f"--qos={slot['qos']}",
             f"--output={root}/queue/.continuation/{name}-%j.log","--requeue"]
        # sbatch accepts integral minutes. Leave setup time before the worker's admission check.
        floor=gpu_minimum_minutes if completion_guard is not None and lane=="gpu" else 10
        minutes=max(floor,(minimum[lane]+gates.BOOTSTRAP_MARGIN+59)//60)
        if fixed_gpu_minimum and lane == "gpu":
            # The worker checks the actual allocation before claiming each task.
            minutes = gpu_minimum_minutes
        cmd.append(f"--time-min={minutes}")
        cmd.append(str(root/"control"/script))
        submit_once(state,persist,key,f"hpq-{sha[:12]}-{key}",cmd)
        available[lane]+=1
    return "waiting"


def register_controller(root, path, sha, plan, state, persist, index, predecessor):
    cpu=next(s for s in plan["slots"] if s["lane"]=="cpu")
    key=f"controller-{index}"
    cmd=[f"--output={root}/queue/.continuation/controller-%j.log",
         f"--partition={cpu['partition']}",f"--qos={cpu['qos']}","--time-min=00:10:00"]
    if predecessor:
        cmd.append(f"--dependency=afterany:{predecessor}")
    cmd += [str(root/"control/dispatch_cpu.sbatch"),str(root),str(path),sha,str(index)]
    return submit_once(state,persist,key,f"hpq-{sha[:12]}-{key}",cmd)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("plan","arm","watch","tick"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--plan-sha256")
    p.add_argument("--short-job")
    p.add_argument("--burst-job")
    p.add_argument("--cpu-job")
    p.add_argument("--cpu-partition",choices=("short","burst"),default="short")
    p.add_argument("--gpu-replacements",type=int)
    p.add_argument("--cpu-replacements",type=int)
    p.add_argument("--controller-windows",type=int)
    p.add_argument("--controller-index",type=int)
    p.add_argument("--terminal-unit",action="append",default=[])
    args=p.parse_args()
    root,path=args.root.resolve(),args.plan.resolve()
    if args.action=="plan":
        if (not args.short_job or not args.burst_job or not all(j.isdigit() for j in
                [args.short_job,args.burst_job]+([args.cpu_job] if args.cpu_job else [])) or
                args.short_job==args.burst_job or any(v is None or v<0 for v in
                (args.gpu_replacements,args.cpu_replacements)) or not args.controller_windows or
                args.controller_windows<1 or not all(gates.valid_id(n) for n in args.terminal_unit)):
            p.error("Register two distinct existing GPU jobs and explicit finite replacement/window counts")
        cpu_qos="burst" if args.cpu_partition=="burst" else "free_short"
        slots=[{"name":name,"lane":lane,"partition":part,"qos":qos,"original":job,"replacements":n}
               for name,lane,part,qos,job,n in
               (("short","gpu","short","free_short",args.short_job,args.gpu_replacements),
                ("burst","gpu","burst","burst",args.burst_job,args.gpu_replacements),
                ("cpu","cpu",args.cpu_partition,cpu_qos,args.cpu_job,args.cpu_replacements))]
        plan={"root":str(root),"slots":slots,"controller_windows":args.controller_windows,
              "terminal_units":args.terminal_unit,"control_sha256":{name:hashlib.sha256((root/"control"/name).read_bytes()).hexdigest()
                                                                   for name in CONTROL}}
        if path.exists() and gates.read(path)!=plan:
            raise ValueError("Refusing to overwrite a different continuation plan")
        if not path.exists():
            job_worker.publish(path,plan)
        print(gates.file_sha(path,gates.file_stamp(path)))
        return
    plan=checked_plan(root,path,args.plan_sha256)
    stop=[]
    for sig in (signal.SIGUSR1,signal.SIGTERM):
        signal.signal(sig,lambda signal_,frame:stop.append(signal_))
    if args.action=="arm":
        with ledger(root,args.plan_sha256) as (state,persist):
            previous=None
            for n in range(1,min(2,plan["controller_windows"])+1):
                previous=register_controller(root,path,args.plan_sha256,plan,state,persist,n,previous)
                if not previous:
                    raise RuntimeError("Unconfirmed scheduler submission; inspect the durable ledger")
        return
    index=args.controller_index
    if args.action=="watch" and (index is None or not 1<=index<=plan["controller_windows"]):
        p.error("The batch controller must supply its registered finite ordinal")
    deadline=time.monotonic()+11*3600+55*60
    while not stop and time.monotonic()<deadline:
        try:
            checked_plan(root,path,args.plan_sha256)
            with ledger(root,args.plan_sha256) as (state,persist):
                if args.action=="watch":
                    job=os.getenv("SLURM_JOB_ID")
                    rec=state["submissions"][f"controller-{index}"]
                    if not job or rec.get("job_id")!=job:
                        raise ValueError("Only the registered Slurm allocation can run this controller window")
                status=advance(root,plan,args.plan_sha256,state,persist)
                if args.action=="watch" and status=="waiting" and index<plan["controller_windows"]:
                    register_controller(root,path,args.plan_sha256,plan,state,persist,index+1,job)
            if status!="waiting" or args.action=="tick":
                print(status,flush=True)
                return
        except (RuntimeError,subprocess.TimeoutExpired) as exc:
            print("SCHEDULER_RETRY",str(exc),flush=True)
            if args.action=="tick":
                raise
        if not stop:
            time.sleep(60)


if __name__=="__main__":
    main()
