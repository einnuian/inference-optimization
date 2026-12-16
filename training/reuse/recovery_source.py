"""Identify train-only corrections on the original, single-prefix Compact rollout."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import digest, read
from .committed_grid import BATCH, RULE, checked_part, labels, load_capture
from .compact import Config
from .extension import visits
from .greedy_states import SHARDS, TRAIN, VALID, validate
from .recovery_loss import MIX, RATE, assign
from .recovery_value import REPAIRS, boundaries
from .verified_arms import FIXED
from .wide import prefix_maps

GRID = "3c24f5edb87e320ceff642f80f758a6807a2d427"
CAPTURES = "1ab8770448a7332e7fa160fa81a80d2e160da224624815d8533943b28817a138"
GRIDS = "b33d71f2c8c61d0b3babfa67b8c173d4b450f4a27ad57a571f76052204bb0a9e"
PLAN = "24dbb94df5cac7432f5eb5e31702ce8fc3a11b1c9d45c33fc3b5c84cd6de53ce"
MATCH = "b984d99769a87c1e3182fea695697682346db4fd01c24e9bf8ac491c685e59ae"
EOS = {151643,151645}
SLOTS = 7
NODES = 31


def receipts(folder):
    return digest([sha_file(folder/f"part-{s:02}"/"complete.json") for s in range(SHARDS)])


def roster(states,split):
    """Check both disjoint rosters. Return only the requested split's pointers."""
    if split not in ("train","validation") or sha_file(states/"inputs.json")!=PLAN or receipts(states)!=CAPTURES:
        raise ValueError("Changed Qwen capture or training split")
    plan = read(states/"inputs.json")
    validate(plan)
    refs = {}
    parts = {}
    for s in range(SHARDS):
        parts[s],rows = checked_part(states,s,plan)
        for r in rows:
            if r["split"]==split:
                refs[r["i"]] = r
    expect = range(TRAIN) if split=="train" else range(TRAIN,TRAIN+VALID)
    if sorted(refs)!=list(expect):
        raise ValueError("Missing, repeated or leaked rows")
    return {i:(refs[i],plan["rows"][i]) for i in expect},parts


def capture(states,record):
    ref,prompt = record
    i = ref["i"]
    path = states/f"part-{i%SHARDS:02}"/f"{i:04}.pt"
    return load_capture(path,ref,prompt,EOS)


def training_grids(grids,s,part,refs):
    folder = grids/f"part-{s:02}"
    info = read(folder/"complete.json")
    sig = info["signature"]
    log = folder/"grids.jsonl"
    expected = dict(release=GRID,checkpoint=FIXED[4608],key="matched-4608",capture=digest(part),
                    split=part["signature"]["plan"],batch=BATCH,rule=RULE)
    if (info["sha256"]!=sha_file(log) or info["count"]!=part["count"]
            or any(sig[k]!=v for k,v in expected.items())):
        raise ValueError("Changed grid inputs")
    for i,line in zip(range(s,TRAIN+VALID,SHARDS),log.read_text().splitlines(),strict=True):
        if i>=TRAIN:
            continue
        row = json.loads(line)
        ref = refs[i][0]
        if (row["i"]!=i or row["split"]!="train" or row["source"]!=ref["sha"]
                or row["signature"]!=sig):
            raise ValueError("Wrong training input")
        path = folder/f"{i:04}.pt"
        if sha_file(path)!=row["sha"]:
            raise ValueError("Changed serialized grid")
        data = torch.load(path,map_location="cpu",weights_only=True)
        if (data.pop("prompt"),data.pop("answer"))!=(ref["prompt"],ref["answer"]):
            raise ValueError("Changed prompt or answer")
        yield i,row,data


def predecessor_counts(data,events):
    """Count each confirmed match and each first recoverable miss on the baseline route.

    Classify an edge by whether the provisional predecessor used to generate
    its shortlist agrees with the predecessor on Qwen's verified path. Exclude
    terminal corrections, whose membership cannot affect the next round.
    """
    greedy = prefix_maps(data["scores"].argmax(-1)).squeeze(-1).tolist()
    labels_by_row = data["target"].tolist()
    result = Counter()
    for i in visits([e.step for e in events]):
        e = events[i]
        count = e.step-1+int(e.kind in REPAIRS)
        for slot in range(count):
            if slot and labels_by_row[i][slot-1]<0:
                raise ArithmeticError("Predecessor missing on the verified route")
            source = "anchor" if slot==0 else (
                "same" if labels_by_row[i][slot-1]==greedy[i][slot-1] else "different")
            kind = e.kind if slot==e.step-1 else "accepted"
            result[f"{slot+1}/{source}/{kind}"] += 1
    return dict(result)


def example(data,answer,row):
    n = len(answer)-1
    c = data["candidates"]
    checks = row["checks"]
    if (n<1 or n!=checks["anchors"] or n!=checks["single_probes"] or checks.get("teacher_single_changes",0)
            or c.shape!=(n,SLOTS,16) or c.dtype!=torch.long or c.min()<0 or c.max()>=Config().vocab
            or (c.diff(dim=-1)<=0).any() or not torch.equal(labels(c,answer),data["target"])
            or row["bounds"]["checks"]!=checks["direct_calls"]):
        raise ValueError("Different original proposal or labels")
    events = boundaries(SimpleNamespace(table=data,limits={"original":checks["direct_calls"]}),NODES)
    if len(events)!=n:
        raise ValueError("Incomplete route")
    _,stats = assign(events,SLOTS)
    return dict(events=[[e.step,e.kind] for e in events],calls=checks["direct_calls"],
                predecessors=predecessor_counts(data,events),stats=stats)


def run(args):
    if receipts(args.grids)!=GRIDS:
        raise ValueError("Changed Compact grid set")
    refs,parts = roster(args.states,"train")
    entries = {}
    totals = Counter()
    for s in range(SHARDS):
        for i,row,data in training_grids(args.grids,s,parts[s],refs):
            _,_,answer = capture(args.states,refs[i])
            item = example(data,answer,row)
            entries[i] = dict(i=i,source=refs[i][0]["sha"],**item)
            totals.update(item["stats"])
            totals.update(calls=item["calls"])
        print("TRAIN",s,len(entries),dict(totals),flush=True)
    rows = [entries[i] for i in range(TRAIN)]
    if set(entries)!=set(refs) or totals["anchors"]!=63309:
        raise ValueError("Different training exposure")
    sig = dict(release=os.environ["REUSE_COMMIT"],checkpoint=FIXED[4608],captures=CAPTURES,plan=PLAN,
               grids=GRIDS,nodes=NODES,mix=MIX,rate=RATE,slots=SLOTS,rows=digest(rows))
    args.out.mkdir(parents=True,exist_ok=False)
    path = args.out/"schedule.json"
    write_json(path,dict(signature=sig,rows=rows,totals=totals))
    print("READY",sha_file(path),sig,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for key in ("states","grids","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    run(parser.parse_args())
