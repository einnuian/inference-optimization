"""Run one CPU update on eight registered replies, then discard the pilot weights."""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path
import time

import torch

from .recovery_source import (GRIDS, SHARDS, capture, example, receipts, roster,
                              training_grids)
from .recovery_update import ARMS, BATCH, initial, packet, readout, students, update


def run(args):
    start = time.monotonic()
    torch.manual_seed(42)
    if receipts(args.grids)!=GRIDS or SHARDS!=BATCH:
        raise ValueError("Trial requires one registered reply per shard")
    refs,parts = roster(args.states,"train")
    print("VERIFIED",len(refs),time.monotonic()-start,flush=True)
    model = initial(args)
    print("WEIGHTS",sum(p.numel() for p in model.parameters()),time.monotonic()-start,flush=True)
    teacher = readout(args.root,args.scratch,"cpu")
    arms,optim = students(model,"cpu")
    print("STUDENTS",time.monotonic()-start,flush=True)

    def inputs():
        for s in range(SHARDS):
            i,row,data = next(training_grids(args.grids,s,parts[s],refs))
            if i!=s:
                raise ValueError("Unexpected row")
            source = capture(args.states,refs[i])
            record = example(data,source[2],row)
            yield packet(teacher,model,source,record)
            print("REPLY",i,time.monotonic()-start,flush=True)

    score = update(arms,optim,teacher,inputs())
    for key,student in arms.items():
        if (any(not torch.isfinite(p).all() for p in student.parameters())
                or all(torch.equal(p,q) for p,q in zip(student.parameters(),model.parameters(),strict=True))):
            raise ArithmeticError(f"Failed optimizer step for {key}")
    for a,b in itertools.combinations(ARMS,2):
        if all(torch.equal(p,q) for p,q in zip(arms[a].parameters(),arms[b].parameters(),strict=True)):
            raise ArithmeticError("Two study arms are identical")
    print("PILOT",score,time.monotonic()-start,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for name in ("root","states","grids","match","scratch"):
        p.add_argument("--"+name,type=Path,required=True)
    run(p.parse_args())
