"""Bound the value of eight more positions on matched seven-slot checkpoints.

The screen uses only the 512 training prompts from the frozen replay study.
For each trajectory it keeps the candidate order and old positions fixed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import digest, read, snapshot
from .committed_grid import FrozenReadout, checked_part, load_capture, table
from .compact import CompactDraft
from .depth_effects import advance
from .depth_pairs import properties
from .diagnostic import read_compact
from .greedy_states import SHARDS, TRAIN, offsets
from .pilot import append
from .route_inputs import PLAN
from .verified_arms import location

STARTING = ("matched-4608", "plain-64", "plain-512", "read-64", "adapter-64")
DENSE = ("read-512", "adapter-512")
TRIAL = "compact-horizon-opportunities-v1"
PARTS = 4
PER_SHARD = 16


def selection(plan, shard):
    if not 0 <= shard < SHARDS:
        raise ValueError("Wrong study or capture shard")
    def key(i):
        row = plan["rows"][i]
        if row["split"] != "train":
            raise ValueError("Only train trajectories may enter this screen")
        return digest([TRIAL, row["prompt"]])
    ids = sorted((i for i in offsets(shard) if i < TRAIN), key=key)
    if len(ids) != TRAIN//SHARDS:
        raise ValueError("Incomplete training group")
    return sorted(ids[:PER_SHARD])


def screen(t, length, checks):
    if length == 1 and not t and not checks:
        return {k: [] for k in ("chain", "global")}
    if (length <= 1 or not t or t["target"].shape != (length-1, 7)
            or checks["teacher_single_changes"] or checks["single_probes"] != length-1):
        raise ValueError("Missing or changed Qwen history")
    methods = advance(t["scores"], t["target"], four=False)
    if properties(methods["global"])["calls"] != checks["direct_calls"]:
        raise ValueError("A direct path differs from the reconstructed one")
    return methods


def bounds(row):
    keys = ("chain", "global")
    if set(row["steps"]) != set(keys) or any(len(v)+1 != row["length"] for v in row["steps"].values()):
        raise ValueError("Missing proposal starts")
    result = {k: properties(row["steps"][k]) for k in keys}
    if result["global"]["calls"] != row["checks"].get("direct_calls", 0):
        raise ValueError("Changed verification count")
    return result


def histories(folder, plan, part):
    if not 0 <= part < PARTS:
        raise ValueError("Unregistered group")
    records = []
    for shard in range(part, SHARDS, PARTS):
        _, rows = checked_part(folder, shard, plan)
        ids = set(selection(plan, shard))
        records.extend((shard, r) for r in rows if r["i"] in ids)
    if len(records) != PER_SHARD*SHARDS//PARTS:
        raise ValueError("Missing training histories")
    return records


def model(args, key, target):
    path, name, expected = location(args, key)
    receipt = None if key in ("matched-4608", "plain-64") else read(path.parent/"trained.json")
    actual, student, sha = read_compact(path, receipt=receipt)
    if (actual, sha) != (name, expected) or student.c.slots != 7:
        raise ValueError("Unexpected parent or update")
    return sha, CompactDraft(student, target, "fresh")


@torch.inference_mode()
def run(args):
    if sha_file(args.states/"inputs.json") != PLAN:
        raise ValueError("Wrong split manifest")
    plan = read(args.states/"inputs.json")
    records = histories(args.states, plan, args.part)
    snap = snapshot(args.root)
    target = FrozenReadout(snap)
    eos = set(read(snap/"generation_config.json")["eos_token_id"])
    keys = DENSE if args.dense else STARTING
    models = {k: model(args, k, target) for k in keys}
    sig = dict(trial=TRIAL, release=os.environ["REUSE_COMMIT"], plan=PLAN,
               models={k: m[0] for k, m in models.items()}, threads=torch.get_num_threads(),
               cpu=torch.backends.cpu.get_cpu_capability(), torch=str(torch.__version__))
    folder = args.out/f"part-{args.part:02}"
    folder.mkdir(exist_ok=False, parents=True)
    log = folder/"steps.jsonl"
    print("START", sig, flush=True)
    with log.open("x") as f:
        for shard, ref in records:
            i = ref["i"]
            payload = args.states/f"part-{shard:02}"/f"{i:04}.pt"
            base, data, answer = load_capture(payload, ref, plan["rows"][i], eos)
            for key in keys:
                t, checks = table(models[key][1], base, data, answer)
                steps = screen(t, len(answer), Counter(checks))
                row = dict(prompt=i, model=key, length=len(answer), steps=steps, checks=dict(checks), source=ref["sha"])
                row["bounds"] = bounds(row)
                append(f, row)
            print("DONE", i, len(answer), flush=True)
    write_json(folder/"complete.json", dict(signature=sig, sha256=sha_file(log), job=os.environ["SLURM_JOB_ID"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("states", "match", "root", "out"):
        p.add_argument("--"+key, required=True, type=Path)
    p.add_argument("--dense", type=Path)
    p.add_argument("--part", type=int, required=True)
    run(p.parse_args())
