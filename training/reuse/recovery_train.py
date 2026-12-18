"""Continue four matched Compact models once over the registered Qwen replies."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import math
import os
from pathlib import Path
import platform
import signal
import time

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import GPUS, device_info, digest, read
from .compact import Config
from .recovery_cache import stage
from .recovery_validation import validation
from .recovery_diagnostics import concentration
from .recovery_loss import ARMS, MIX, RATE
from .recovery_source import (CAPTURES, GRIDS, NODES, PLAN, SLOTS, TRAIN, capture, roster)
from .recovery_update import (BATCH, CHUNK, LR, RECEIPT, STEPS, initial, packet,
                              readout, students, update)
from .supervision import selection
from .train import atomic_save
from .verified_arms import FIXED

SOURCE = "e9358096cd8c25c4ad8deade892ebb0851d24d41"
SCHEDULE = "49cc4720f364ea043187f9af3b1243ce7f0b8b1f5c567be020e81bfd3c75c493"
SEED = 42
STOP = False


def request_pause(*_):
    global STOP
    STOP = True


def schedule(path,refs):
    if sha_file(path)!=SCHEDULE:
        raise ValueError("Use the registered private schedule")
    data = read(path)
    rows = data["rows"]
    if (data["signature"]!=dict(release=SOURCE,checkpoint=FIXED[4608],captures=CAPTURES,
            plan=PLAN,grids=GRIDS,nodes=NODES,mix=MIX,rate=RATE,slots=SLOTS,rows=digest(rows))
            or len(rows)!=TRAIN or len(refs)!=TRAIN or TRAIN!=STEPS*BATCH):
        raise ValueError("Different recovery experiment")
    for i,row in enumerate(rows):
        ref,prompt = refs[i]
        if (row["i"]!=i or row["source"]!=ref["sha"] or ref["i"]!=i
                or ref["split"]!="train" or prompt["split"]!="train"
                or len(row["events"])!=ref["length"]-1):
            raise ValueError("Changed schedule order, exposure or split")
    return rows


def design(release,gpu):
    order = selection(range(TRAIN),TRAIN,seed=SEED)
    return dict(release=release,source=SOURCE,initial=FIXED[4608],teacher=RECEIPT,
                inputs=SCHEDULE,order=digest(order),arms=list(ARMS),nodes=NODES,
                batch=BATCH,chunk=CHUNK,steps=STEPS,mix=MIX,rate=RATE,lr=LR,seed=SEED,
                train=TRAIN,model=asdict(Config()),gpu=gpu,torch=str(torch.__version__)),order


def audit(log,order,rows):
    if len(log)>STEPS:
        raise ValueError("Extra update")
    for step,rec in enumerate(log,1):
        ids = order[BATCH*(step-1):BATCH*step]
        count = sum(len(rows[i]["events"]) for i in ids)
        if (rec["step"]!=step or rec["indices"]!=ids or len(set(ids))!=BATCH
                or rec["anchors"]!=count or not 0<=rec["teacher_changes"]<=count
                or not 0<rec["wall_seconds"]<math.inf):
            raise ValueError("Changed update order or counts")
        if any((k in rec)!=(step in (1,32,64)) for k in ("gradient","change")):
            raise ValueError("Incomplete gradient diagnostic")
        for key in ("losses","norms","clip"):
            vals = rec[key]
            if set(vals)!=set(ARMS) or any(not math.isfinite(v) for v in vals.values()):
                raise ValueError("Missing or invalid arm result")


def state(arms,opts,spec,log):
    return dict(signature=spec,log=log,models={k:m.state_dict() for k,m in arms.items()},
                optimizers={k:o.state_dict() for k,o in opts.items()})


def restore(path,arms,opts,spec):
    receipt = read(path/"resume.json")
    saved = path/"resume.pt"
    if receipt["sha"]!=sha_file(saved):
        raise ValueError("Different resume checkpoint")
    obj = torch.load(saved,map_location="cpu",weights_only=True)
    if (obj["signature"]!=spec or receipt["steps"]!=len(obj["log"])
            or not 0<len(obj["log"])<STEPS):
        raise ValueError("Incompatible partial update history")
    for key in ARMS:
        arms[key].load_state_dict(obj["models"][key],strict=True)
        opts[key].load_state_dict(obj["optimizers"][key])
        if (len(opts[key].state)!=len(list(arms[key].parameters()))
                or any(float(s["step"])!=len(obj["log"]) for s in opts[key].state.values())):
            raise ValueError("Incomplete optimizer history")
    return obj["log"]


def save_resume(out,arms,opts,spec,log):
    path = out/"resume.pt"
    atomic_save(path,state(arms,opts,spec,log))
    write_json(out/"resume.json",dict(steps=len(log),sha=sha_file(path)))


def export(out,arms,spec):
    records = {}
    for key,net in arms.items():
        if any(p.dtype!=torch.float32 or not torch.isfinite(p).all() for p in net.parameters()):
            raise FloatingPointError("Invalid final parameters")
        path = out/(key+".pt")
        atomic_save(path,dict(arm=key,signature=spec,step=STEPS,model=net.state_dict()))
        records[key] = sha_file(path)
    return records


def run(args):
    begin = time.monotonic()
    signal.signal(signal.SIGUSR1,request_pause)
    signal.signal(signal.SIGTERM,request_pause)
    torch.manual_seed(SEED)
    device = "cpu" if args.gpu=="cpu" else "cuda"
    release = os.environ["REUSE_COMMIT"]
    hardware = (dict(host=platform.node(),cpu=torch.backends.cpu.get_cpu_capability())
                if device=="cpu" else device_info(args.gpu))
    spec,order = design(release,args.gpu)
    refs,_ = roster(args.states,"train")
    rows = schedule(args.schedule,refs)
    out = args.out
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    write_json(out/"concentration.json",concentration(rows,SLOTS))
    allocation = dict(job=os.environ["SLURM_JOB_ID"],threads=torch.get_num_threads(),
                      hardware=hardware,prior=None if not args.resume else sha_file(args.resume/"resume.json"))
    write_json(out/"start.json",dict(signature=spec,allocation=allocation))
    print("START",allocation,spec,flush=True)
    parent = initial(args)
    arms,optim = students(parent,device)
    log = restore(args.resume,arms,optim,spec) if args.resume else []
    audit(log,order,rows)
    start_step = len(log)
    teacher = readout(args.root,args.scratch/"teacher",device)
    states = stage(args.cache/"train.zip",refs,args.scratch/"train")
    print("STAGED",start_step,time.monotonic()-begin,flush=True)
    for step in range(start_step,STEPS):
        if STOP:
            if len(log)>start_step:
                save_resume(out,arms,optim,spec,log)
            print("PAUSED",step,flush=True)
            raise SystemExit(75)
        ids = order[BATCH*step:BATCH*(step+1)]
        frames = (packet(teacher,parent,capture(states,refs[i]),rows[i]) for i in ids)
        rec = update(arms,optim,teacher,frames,measure=step+1 in (1,32,64))
        log.append(dict(step=step+1,indices=ids,job=allocation["job"],**rec))
        print("UPDATE",step+1,rec,flush=True)
        if device=="cpu" and step+1==STEPS//2:
            save_resume(out,arms,optim,spec,log)
    audit(log,order,rows)
    if len(log)!=STEPS or sum(x["anchors"] for x in log)!=63309:
        raise ArithmeticError("Incomplete exposure")
    weights = export(out,arms,spec)
    write_json(out/"complete.json",dict(signature=spec,allocation=allocation,log=log,
        files=weights,concentration=sha_file(out/"concentration.json"),
        elapsed=time.monotonic()-begin,start_step=start_step,
        peak_memory=torch.cuda.max_memory_allocated() if device=="cuda" else None))
    print("COMPLETE",sum(x["anchors"] for x in log),sum(x["teacher_changes"] for x in log),
          time.monotonic()-begin,weights,flush=True)
    # Only the disposable recovery point in this new run becomes redundant.
    if (out/"resume.json").exists():
        (out/"resume.json").unlink()
        (out/"resume.pt").unlink()
    del arms,optim
    if device=="cuda":
        torch.cuda.empty_cache()
    validation(args,teacher,parent)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for field in ("root","match","cache","states","scratch","schedule","out","resume"):
        parser.add_argument("--"+field,type=Path,required=field!="resume")
    parser.add_argument("--gpu",choices=["cpu",*GPUS],required=True)
    run(parser.parse_args())
