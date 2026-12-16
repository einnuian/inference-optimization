"""Run matched, training-split tests of alternative shortlist construction."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import digest, read, snapshot
from .committed_grid import FrozenReadout, checked_part, load_capture
from .compact import CompactDraft
from .diagnostic import read_compact
from .extension import visits
from .leaf_report import paired, resample
from .paired import export
from .pilot import append
from . import pool_codes
from .pool_replay import POLICIES, study
from .pool_tree import KEEP
from .route_inputs import EOS, GRID, PARTS, PLAN, TRAIN, load_payload, single_part
from .verified_arms import FIXED, location


def statistics(rows, policies=POLICIES, controls=("recursive","parallel","greedy","wide")):
    if not rows or len(set(r["case"] for r in rows))!=len(rows):
        raise ValueError("Missing or duplicate replies")
    counts = Counter()
    for r in rows:
        counts.update(r["stats"])
        if set(r["results"])!=set(policies):
            raise ValueError("Incomplete comparison")
        for v in r["results"].values():
            if (len(v["steps"])!=r["anchors"] or len(visits(v["steps"]))!=v["calls"]
                    or any(not 1<=s<=min(8,r["anchors"]-i) for i,s in enumerate(v["steps"]))):
                raise ValueError("Incorrect trajectory")
    def values(key,field):
        return [r["results"][key][field] for r in rows]
    total = []
    for key in policies:
        e = {field:sum(values(key,field)) for field in ("calls","present","common_gain","longer","shorter")}
        total.append(dict(rule=key,replies=len(rows),anchors=sum(x["anchors"] for x in rows),
                          **e,omitted=counts["absent_different"],returns=counts[key+"_returns"],
                          gains=counts[key+"_gains"]))
    weights = resample([x["stratum"] for x in rows])
    effects = []
    for a in controls:
        for b in policies:
            if a==b:
                continue
            first,second = values(a,"calls"),values(b,"calls")
            effects.append(dict(control=a,policy=b,base=sum(first),calls=sum(second),
                                **paired(first,second,weights)))
    return total,effects,counts


def run(args):
    design, contrasts = {}, {}
    if args.design=="codes16-v1":
        design = dict(k=KEEP, policies=pool_codes.POLICIES, generate=pool_codes.variants)
        contrasts = dict(policies=pool_codes.POLICIES, controls=pool_codes.POLICIES)
    if sha_file(args.states/"inputs.json")!=PLAN or torch.get_num_threads()!=16:
        raise ValueError("Expected the frozen 512/128 split on 16 CPU threads")
    model,key,checksum = location(args,"matched-4608")
    name,net,sha = read_compact(model)
    if name!=key or checksum!=sha or sha!=FIXED[4608]:
        raise ValueError("Wrong model")
    plan = read(args.states/"inputs.json")
    path = snapshot(args.root)
    draft = CompactDraft(net,FrozenReadout(path),"fresh")
    part = f"part-{args.shard:02}"
    manifest,refs = checked_part(args.states,args.shard,plan)
    grid,records = single_part(args.grids/part,plan,manifest,refs)
    args.out.mkdir(parents=True,exist_ok=False)
    log = args.out/"paths.jsonl"
    rows = []
    begin = time.monotonic()
    with log.open("x") as stream:
        for ref,r in zip(refs,records,strict=True):
            i = ref["i"]
            if i>=TRAIN:
                continue
            if ref["split"]!="train" or r["split"]!="train":
                raise ValueError("Invalid training reference")
            filename = f"{i:04}.pt"
            prompt = plan["rows"][i]
            base,x,answer = load_capture(args.states/part/filename,ref,prompt,EOS)
            original = load_payload(args.grids/part/filename,r["sha"],ref["prompt"],ref["answer"])
            result = study(draft,base,x,answer,original,r["checks"]["direct_calls"],**design)
            row = dict(case=i,stratum=prompt["source"],**result)
            append(stream,row)
            rows.append(row)
            print("POOL",i,len(rows),{k:v["calls"] for k,v in result["results"].items()},
                  round(time.monotonic()-begin,2),flush=True)
    checked = [json.loads(s) for s in log.read_text().splitlines()]
    if [r["case"] for r in checked]!=list(range(args.shard,TRAIN,PARTS)) or checked!=rows:
        raise ArithmeticError("Different training roster or recorded path")
    totals,effects,meta = statistics(checked, **contrasts)
    files = {log.name:sha_file(log)}
    for label,data in (("totals",totals),("effects",effects)):
        p = args.out/(label+".csv")
        p.write_text(export(data))
        files[p.name] = sha_file(p)
    write_json(args.out/"complete.json",dict(checkpoint=sha,captures=digest(manifest),grid=digest(grid),
        grid_source=GRID,release=os.environ["REUSE_COMMIT"],job=os.environ["SLURM_JOB_ID"],
        array=os.environ.get("SLURM_ARRAY_JOB_ID"),task=os.environ.get("SLURM_ARRAY_TASK_ID"),
        host=os.uname().nodename.split(".")[0],cpu=torch.backends.cpu.get_cpu_capability(),
        torch=str(torch.__version__),threads=torch.get_num_threads(),
        files=files,stats=meta,plan=PLAN,shard=args.shard,version=args.design))
    print("COMPLETE",files,dict(meta),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for key in ("root","states","grids","match","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--shard",type=int,choices=range(PARTS),required=True)
    parser.add_argument("--design",choices=("pool64-v1","codes16-v1"),default="pool64-v1")
    run(parser.parse_args())
