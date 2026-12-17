"""Audit the ceiling for extra Compact slots on a training-only subset."""
from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path

from ..candidate_retention import sha_file, write_json
from .artifacts import read
from .depth_pairs import paired_rows
from .greedy_states import CAP, SHARDS
from .paired import export
from .parent_bounds import DENSE, PARTS, PER_SHARD, PLAN, STARTING, TRIAL, bounds, histories
from .route_inputs import verified_part
from .verified_arms import location

RELEASE = "7e8310aba6aa250782fe3706758d7e1aa4beed7b"


def check(row, shard, ref, name):
    if ((row["prompt"], row["model"], row["length"], row["source"]) !=
            (ref["i"], name, ref["length"], ref["sha"]) or ref["split"] != "train" or
            ref["i"] % SHARDS != shard or not 1 <= ref["length"] <= CAP):
        raise ValueError("Reference, model, or split changed")
    n = row["length"]-1
    checks = Counter(row["checks"])
    result = bounds(row)
    if (result != row["bounds"] or checks["teacher_single_changes"] or
            checks["anchors"] != n or checks["single_probes"] != n or
            any(type(v) is not int or not 0 <= v <= n for v in checks.values()) or
            (n > 0 and checks["batch_calls"] == 0) or (not n and checks)):
        raise ValueError("Inconsistent proposal checks or recomputed bounds")
    return [dict(model=name, horizon=CAP, prompt=ref["i"], stratum=shard,
                 policy=k, **v) for k, v in result.items()]


def collect(args):
    if sha_file(args.states/"inputs.json") != PLAN:
        raise ValueError("Changed input manifest")
    plan = read(args.states/"inputs.json")
    keys = DENSE if args.dense else STARTING
    checksums = {}
    for key in keys:
        path, _, sha = location(args, key)
        if sha_file(path) != sha or sha in checksums.values():
            raise ValueError("Wrong or duplicated checkpoint")
        checksums[key] = sha
    expected = dict(release=RELEASE, trial=TRIAL, threads=16, plan=PLAN, models=checksums)
    details, receipts = [], []
    for part in range(PARTS):
        obs = [(s, r, k) for s, r in histories(args.states, plan, part) for k in keys]
        proof, rows = verified_part(args.grids/f"part-{part:02}", "steps.jsonl", len(obs))
        if any(proof["signature"][k] != v for k, v in expected.items()):
            raise ValueError("Changed treatment or source")
        for row, (s, r, key) in zip(rows, obs, strict=True):
            details.extend(check(row, s, r, key))
        receipts.append(proof)
    ids = {(r["model"], r["prompt"], r["policy"]) for r in details}
    if len(ids) != len(details) or len(ids) != 2*SHARDS*PER_SHARD*len(keys):
        raise ValueError("Missing or duplicate contrast")
    return details, receipts


def run(args):
    details, receipts = collect(args)
    estimates = paired_rows(details, extension=True)
    args.out.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, result in (("matched", details), ("ceilings", estimates)):
        f = args.out/(name+".csv")
        f.write_text(export(result))
        files[name] = dict(sha256=sha_file(f), rows=len(result))
    write_json(args.out/"complete.json", dict(job=os.environ["SLURM_JOB_ID"], source=receipts,
               files=files, release=os.environ["REUSE_COMMIT"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("states", "match", "root", "out", "grids"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--dense", type=Path)
    run(parser.parse_args())
