"""Check every observed call against the original trajectory and report paired effects."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import os
from pathlib import Path

from ..candidate_retention import sha_file, write_json
from .extension import visits
from .leaf_report import paired, resample
from .paired import export
from .pool_math import BASE, DESIGN, SHARDS
from .pool_transfer import C_RULES, D_RULES
from .route_inputs import verified_part

RELEASE = "6cb35ac15474d477c75844a62fa31c0c4bbfc18a"
RULES = {"spine":D_RULES,"compact":C_RULES}
ORIGINAL = {"spine":454,"compact":1895}
TARGET = "marginal_mass"


def check_path(path,length,depth):
    """Validate one sequence of steps, including the final target token."""
    pos = 0
    counts = Counter()
    for start,step,kind in path:
        left = length-1-pos
        if (type(start) is not int or type(step) is not int or start!=pos
                or not 1 <= step <= min(depth+1,left)):
            raise ValueError("Noncontiguous or impossible verification step")
        if step==left:
            allowed = ("end",)
        elif step==depth+1:
            allowed = ("depth",)
        else:
            allowed = ("absent","pruned")
        if kind not in allowed:
            raise ValueError("The stated cause of a miss is incompatible with the step")
        counts[kind] += 1
        pos += step
    if pos != length-1 or counts["end"] != 1:
        raise ValueError("The verified path ends before the recorded reply")
    return counts

REFERENCE = "c2f3b44aba58a2a1e5dba60c2ca9e928e667cd4af5a91f65bed41d6b90d8b34d"
CAUSES = ("absent","pruned","depth","end")
DEPTHS = {"compact":7,"spine":31}


def original_paths(file):
    if sha_file(file) != REFERENCE:
        raise ValueError("Wrong source for the frozen trajectories")
    with file.open() as f:
        items = list(csv.DictReader(f))
    codes = dict(a="absent",p="pruned",d="depth",t="end")
    result = {}
    for row in items:
        if row["horizon"]!="2048" or row["nodes"]!="31":
            continue
        model, i = row["model"],int(row["case"])
        if (model,i) in result or row["split"]!="math":
            raise ValueError("A baseline occurs more than once or uses another workload")
        steps = list(map(int,row["steps"].split()))
        kinds = row["kinds"]
        if len(steps) != len(kinds):
            raise ValueError("Missing end of the baseline")
        result[model,i] = [[j,steps[j],codes[kinds[j]]] for j in visits(steps)]
    if set(result) != {(m,i) for m in RULES for i in range(24)}:
        raise ValueError("Incomplete math sample")
    for m,total in ORIGINAL.items():
        if sum(len(result[m,i]) for i in range(24)) != total:
            raise ArithmeticError("Baseline calls changed")
    return result


def validate(row,base,original):
    i,n = row["index"],row["length"]
    if (i!=base["index"] or n!=base["length"] or row["original"]!=base["sha256"]
            or row["teacher"]!={k:base["audit"][k] for k in ("choices","departures")}):
        raise ValueError("Different answer or teacher history")
    for key,rules in RULES.items():
        trials = row[key]["paths"]
        if set(trials)!=set(rules) or trials[rules[0]]!=original[key,i]:
            raise ValueError("Incomplete panel or changed baseline path")
        starts = set()
        for path in trials.values():
            check_path(path,n,DEPTHS[key])
            starts.update(x[0] for x in path)
        audit = row[key]["checks"]
        if (audit["starts"]!=len(starts) or (key=="spine" and not 0<=audit["widened_rounding"]<=len(starts))):
            raise ValueError("Mismatched number of baseline checks")


def collect(args):
    if not args.array.isdigit() or args.runs.parent.name!=RELEASE or args.runs.name!=args.array:
        raise ValueError("Use a single complete job array")
    original = original_paths(args.original)
    records, manifests = [], []
    for s in range(SHARDS):
        part = f"part-{s:02}"
        ref = args.grids/part
        if sha_file(ref/"complete.json") != BASE[s]:
            raise ValueError("Unexpected grid")
        _,baseline = verified_part(ref,"tables.jsonl",4)
        folder = args.runs/part
        signature,rows = verified_part(folder,"traces.jsonl",4)
        expected = dict(release=RELEASE,array=args.array,shard=s,design=DESIGN,original=BASE[s])
        if (not signature["job"].isdigit() or any(signature[k]!=v for k,v in expected.items())
                or [x["index"] for x in rows]!=list(range(s,24,SHARDS))):
            raise ValueError("Changed task, immutable release or request order")
        for row, fixed in zip(rows,baseline,strict=True):
            validate(row,fixed,original)
        manifests.append(dict(**signature,hash=sha_file(folder/"complete.json")))
        records.extend(rows)
    if (len({r["job"] for r in manifests})!=SHARDS or sum(x["length"] for x in records)!=7581
            or sum(len(x["teacher"]["departures"]) for x in records)!=26):
        raise ArithmeticError("Missing job or changed label population")
    return sorted(records,key=lambda r:r["index"]),manifests


def analyze(rows):
    if [r["index"] for r in rows]!=list(range(24)):
        raise ValueError("Expected the same questions in the original order")
    w = resample([i%4 for i in range(24)])
    totals,pairs = [],[]
    for model,rules in RULES.items():
        counts = {}
        for rule in rules:
            reasons = Counter()
            counts[rule] = []
            for r in rows:
                path = r[model]["paths"][rule]
                counts[rule].append(len(path))
                reasons.update(check_path(path,r["length"],DEPTHS[model]))
            n = sum(counts[rule])
            totals.append(dict(model=model,method=rule,replies=len(rows),calls=n,
                               mean_advance=sum(x["length"]-1 for x in rows)/n,
                               **{k:reasons[k] for k in CAUSES}))
        controls = [rules[0],"greedy_mass","marginal","base_mass","wide"]
        if model=="compact":
            controls.extend(["parallel","path"])
        for old in controls:
            for new in rules:
                if (old==new or (old!=rules[0] and new!=TARGET
                                 and not (old=="path" and new=="distribution"))):
                    continue
                a,b = counts[old],counts[new]
                ref,alt = sum(a),sum(b)
                leave = [100*((ref-x)-(alt-y))/(ref-x) for x,y in zip(a,b,strict=True)]
                pairs.append(dict(model=model,control=old,candidate=new,
                    primary=int(old==rules[0] and new==TARGET),baseline=ref,calls=alt,saved=ref-alt,
                    **paired(a,b,w),omit_low=min(leave),omit_high=max(leave),break_even_ratio=ref/alt))
    return dict(totals=totals, comparisons=pairs)


def main(args):
    rows,sources = collect(args)
    result = analyze(rows)
    args.out.mkdir(parents=True,exist_ok=False)
    files = {}
    for name,values in result.items():
        p = args.out/(name+".csv")
        p.write_text(export(values))
        files[name] = dict(count=len(values),sha256=sha_file(p))
    checks = {m:dict(sum((Counter(r[m]["checks"]) for r in rows),Counter())) for m in RULES}
    write_json(args.out/"complete.json",dict(release=os.environ["REUSE_COMMIT"],
               job=os.environ["SLURM_JOB_ID"],reference=REFERENCE,sources=sources,
               draws=10000,seed=20261213,checks=checks,files=files))
    print("PRIMARY",[row for row in result["comparisons"] if row["primary"]])
    print("VERIFIED",files,checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("grids","runs","original","out"):
        parser.add_argument("--"+arg,type=Path,required=True)
    parser.add_argument("--array",required=True)
    main(parser.parse_args())
