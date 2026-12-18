"""Replay both drafters with matched selection rules on a fixed dev panel."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import digest, source, target_model
from .compact import CompactDraft
from .cpu_quality import FROZEN
from .diagnostic import read_compact
from .full_grid import KEY, PROTOCOL, SHARDS, streams, teacher
from .graphdraft import GraphTree
from .math_panel import CAPACITY
from .pilot import append
from .pool_transfer import compare_compact, compare_spine
from .quality_cases import D31, study
from .rivals import load_rival
from .route_inputs import MATH, load_payload, verified_part
from .verified_arms import FIXED, location

BASE = (
    "4cbb905c5fc472736981b8f7488f4f085c5db836981714834531bc16680e8541",
    "23400c3fc016e5a96cb42de6a47293e8bf8cb1a33704e45b7cfc185f0c1eed56",
    "10333eb2b003a25b163dc0543e22cab630463aa78b50385c7dcca5aa2d8db908",
    "69bb227a7b87b5fd91455c60a14079a869b3fa5b6543b6b0001ba1352dd9adeb",
    "0ac5ae3104d6365dfd84251e7b9f3f416975c451825a40498bfc2cdc925ed6df",
    "2156f218e1ae5b2cddf5ea698d3ad966a0e9d0f26e7b8a8d5887399249c93b8b",
)
DESIGN = "pool-transfer-v1"


def verified_rows(grids, shard, examples, revision):
    if not 0 <= shard < SHARDS:
        raise ValueError("Unknown reference shard")
    path = grids/f"part-{shard:02}"
    if sha_file(path/"complete.json") != BASE[shard]:
        raise ValueError("Original CPU evidence changed")
    receipt,rows = verified_part(path,"tables.jsonl",4)
    indices = list(range(shard,24,SHARDS))
    environment = dict(protocol=PROTOCOL,study=FROZEN,compact=FIXED[4608],spine=revision,
        torch=str(torch.__version__),cpu=torch.backends.cpu.get_cpu_capability(),
        threads=16,release=MATH)
    if receipt != dict(environment=environment,indices=indices,sha256=receipt["sha256"]):
        raise ValueError("Different math study, drafter or CPU configuration")
    for row,i in zip(rows,indices,strict=True):
        prompt,answer = examples[i]
        if (row["index"] != i or row["environment"] != environment or row["length"] != len(answer)
                or row["prompt"] != digest(prompt) or row["answer"] != digest(answer)):
            raise ValueError("Changed original prompts or labels")
    return path,rows


@torch.inference_mode()
def run(args):
    if torch.get_num_threads()!=16:
        raise ValueError("Use the same CPU thread count as the earlier replay")
    source(args.root)
    torch.manual_seed(42)
    panel = study(args)
    examples = streams(panel)
    revision = Path(panel["paths"]["dspine"]).name
    path,refs = verified_rows(args.grids,args.shard,examples,revision)
    file,name,checksum = location(args,KEY)
    actual,model,sha = read_compact(file)
    if (actual,sha) != (name,checksum) or checksum!=FIXED[4608]:
        raise ValueError("Different Compact checkpoint")
    net = target_model(panel["paths"]["target"],device="cpu",disable_mmap=True)
    weights,rev = load_rival(args.root,"dspine",net,"cpu")
    if rev!=revision:
        raise ValueError("Different DSpine checkpoint")
    spine = GraphTree(weights,"dspine",D31,net,capacity=CAPACITY)
    compact = CompactDraft(model,net,"fresh")
    root = args.out/f"part-{args.shard:02}"
    root.mkdir(parents=True,exist_ok=False)
    log = root/"traces.jsonl"
    print("READY",args.shard,[x["index"] for x in refs],flush=True)
    with log.open("x") as stream:
        for r in refs:
            i = r["index"]
            prompt,answer = examples[i]
            original = load_payload(path/f"{i:02}.pt",r["sha256"],r["prompt"],r["answer"])
            start = time.monotonic()
            hidden,audit = teacher(net,spine,compact,prompt,answer)
            if {k:r["audit"][k] for k in audit} != audit:
                raise ArithmeticError("The teacher projection changed")
            print("TEACHER",i,len(answer),len(audit["departures"]),flush=True)
            record = dict(index=i,length=len(answer),original=r["sha256"],teacher=audit,
                          spine=compare_spine(spine,hidden,prompt,answer,original["spine"]),
                          compact=compare_compact(compact,hidden,prompt,answer,original["compact"]))
            append(stream,record)
            print("MATH",i,{k:{p:len(x) for p,x in record[k]["paths"].items()}
                         for k in ("spine","compact")},round(time.monotonic()-start),flush=True)
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    if [r["index"] for r in rows] != list(range(args.shard,24,SHARDS)):
        raise ValueError("Incomplete replay")
    write_json(root/"complete.json",dict(release=os.environ["REUSE_COMMIT"],job=os.environ["SLURM_JOB_ID"],
        array=os.environ["SLURM_ARRAY_JOB_ID"],shard=args.shard,design=DESIGN,original=BASE[args.shard],
        sha256=sha_file(log),host=os.uname().nodename.split(".")[0]))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for key in ("root","reference","study","match","grids","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--shard",type=int,choices=range(SHARDS),required=True)
    run(parser.parse_args())
