"""Verify the six proposal rules against the original Compact trajectories."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path

from ..candidate_retention import sha_file, write_json
from .artifacts import digest, read
from .committed_grid import checked_part
from .extension import visits
from .paired import export
from .pool_codes import POLICIES
from .pool_run import statistics
from .route_inputs import GRID, PARTS, PLAN, TRAIN, single_part
from .verified_arms import FIXED

RELEASE = "13654dcd8fba11344ec2e83c11c87f11a7bce2a3"
TRAJECTORIES = "84bed01de97f2c41076bffbf773f49b284ac14b8594bbd8af4f9d1c21ea77ac2"
SHARDS = tuple(range(1, PARTS))
PRIMARY = ("path", "distribution")


def reference(path):
    if sha_file(path) != TRAJECTORIES:
        raise ValueError("The baseline trajectories changed")
    with path.open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train" and int(r["nodes"]) == 31]
    if ([int(x["case"]) for x in rows] != list(range(TRAIN))
            or any(r["model"] != "compact" or r["horizon"] != "128" for r in rows)):
        raise ValueError("The baseline roster changed")
    return [(list(map(int, r["steps"].split())), r["kinds"]) for r in rows]


def verify_case(row, steps, kinds, source):
    """Recompute the path, classification totals and common-start comparisons."""
    n = len(steps)
    if (row["stratum"] != source or row["anchors"] != n or n != len(kinds)
            or row["results"]["recursive"]["steps"] != steps or not n):
        raise ValueError("Changed source, length or baseline")
    common = visits(steps)
    count = Counter(row["stats"])
    if any(type(v) is not int or v < 0 for v in count.values()):
        raise ValueError("Invalid event count")
    for kind in ("absent", "pruned"):
        total = sum(count[kind+"_"+s] for s in ("anchor", "same", "different"))
        marker = kind[0]
        if (total != sum(kinds[i] == marker for i in common)
                or count[kind+"_anchor"] != sum(kinds[i] == marker and steps[i] == 1 for i in common)):
            raise ValueError("The first missing edges changed")
    limit = count["absent_different"]
    if count["oracle_returns"] > limit:
        raise ValueError("Impossible diagnostic count")
    for key, result in row["results"].items():
        route = result["steps"]
        if len(route) != n or any(type(v) is not int or not 1 <= v <= min(8,n-i) for i,v in enumerate(route)):
            raise ValueError("Invalid new advances")
        diff = [route[i]-steps[i] for i in common]
        if (result["calls"] != len(visits(route)) or result["common_gain"] != sum(diff)
                or result["longer"] != sum(x > 0 for x in diff)
                or result["shorter"] != sum(x < 0 for x in diff)
                or not 0 <= result["present"] <= sum(min(7,i+1) for i in range(n))
                or not count[key+"_gains"] <= count[key+"_returns"] <= limit
                or count[key+"_gains"] > result["longer"]):
            raise ValueError("Inconsistent reference comparison")
    return count


def collect(args):
    plan = read(args.states/"inputs.json")
    if sha_file(args.states/"inputs.json") != PLAN or not args.array.isdigit():
        raise ValueError("Wrong data plan or job array")
    original = reference(args.original)
    parts, all_rows = {}, []
    for d in sorted((args.runs/RELEASE).glob("*/complete.json")):
        receipt = read(d)
        if receipt["array"] != args.array:
            continue
        job, shard = receipt["job"], receipt["shard"]
        if (not job.isdigit() or not d.parent.name.startswith(job+"-") or shard not in SHARDS
                or receipt["task"] != str(shard) or shard in parts):
            raise ValueError("Wrong array membership")
        manifest, refs = checked_part(args.states, shard, plan)
        grid, _ = single_part(args.grids/f"part-{shard:02}", plan, manifest, refs)
        sig = dict(release=RELEASE, plan=PLAN, checkpoint=FIXED[4608], grid_source=GRID,
                   version="codes16-v1", captures=digest(manifest), grid=digest(grid), threads=16)
        if any(receipt[k] != v for k,v in sig.items()):
            raise ValueError("Wrong source, grid, model or protocol")
        files = receipt["files"]
        if (set(files) != {"totals.csv", "effects.csv", "paths.jsonl"}
                or any(sha_file(d.parent/name) != sha for name,sha in files.items())):
            raise ValueError("Incomplete or changed output")
        rows = [json.loads(line) for line in (d.parent/"paths.jsonl").read_text().splitlines()]
        if [r["case"] for r in rows] != list(range(shard, TRAIN, PARTS)):
            raise ValueError("Different training roster or order")
        for r in rows:
            i = r["case"]
            verify_case(r, *original[i], plan["rows"][i]["source"])
        totals, effects, stats = statistics(rows, POLICIES, POLICIES)
        if (stats != receipt["stats"] or export(totals) != (d.parent/"totals.csv").read_text()
                or export(effects) != (d.parent/"effects.csv").read_text()):
            raise ValueError("Failed to reconstruct published counts")
        parts[shard] = dict(job=job, hash=sha_file(d), host=receipt["host"], cpu=receipt["cpu"],
                            torch=receipt["torch"])
        all_rows.extend(rows)
    if (set(parts) != set(SHARDS) or len({x["job"] for x in parts.values()}) != len(SHARDS)
            or len({(x["cpu"],x["torch"]) for x in parts.values()}) != 1
            or sum(x["anchors"] for x in all_rows) != 55642):
        raise ValueError("Expected seven distinct tasks on compatible CPUs")
    return sorted(all_rows, key=lambda r:r["case"]), parts


def tables(rows):
    total, pairs, meta = statistics(rows, POLICIES, POLICIES)
    retained = []
    for r in pairs:
        if POLICIES.index(r["control"]) >= POLICIES.index(r["policy"]):
            continue
        a,b = r["control"], r["policy"]
        ref, new = r["base"], r["calls"]
        changes = []
        for sample in rows:
            x, y = (sample["results"][k]["calls"] for k in (a,b))
            changes.append(100*((ref-x)-(new-y))/(ref-x))
        retained.append(dict(primary=int((a,b) == PRIMARY), **r, saved=ref-new,
                             omit_low=min(changes), omit_high=max(changes),
                             break_even_ratio=ref/new))
    group = []
    for number, source in enumerate(sorted({x["stratum"] for x in rows}), 1):
        data = [x for x in rows if x["stratum"] == source]
        calls = {k:sum(r["results"][k]["calls"] for r in data) for k in POLICIES}
        group.append(dict(group=number, replies=len(data), anchors=sum(r["anchors"] for r in data), **calls))
    return dict(totals=total, pairs=retained, groups=group), meta


def run(args):
    rows, parts = collect(args)
    result, meta = tables(rows)
    args.out.mkdir(parents=True,exist_ok=False)
    files = {}
    for key, values in result.items():
        path = args.out/(key+".csv")
        path.write_text(export(values))
        files[key] = dict(sha256=sha_file(path), count=len(values))
    write_json(args.out/"complete.json",dict(release=os.environ["REUSE_COMMIT"], job=os.environ["SLURM_JOB_ID"],
        array=args.array, tasks=parts, source=RELEASE, original=TRAJECTORIES, files=files,
        draws=10000, seed=20261213, stats=meta))
    print("PRIMARY",next(r for r in result["pairs"] if r["primary"]))
    print("VERIFIED",files,dict(meta))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--array", required=True)
    for name in ("states", "grids", "original", "runs", "out"):
        parser.add_argument("--"+name,type=Path,required=True)
    run(parser.parse_args())
