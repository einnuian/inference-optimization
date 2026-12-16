"""Test whether the other tree's observed progress helps select the next tree."""
from __future__ import annotations

import argparse
from collections import defaultdict
import os
from pathlib import Path

import numpy as np

from ..candidate_retention import sha_file, write_json
from .feedback import POLICIES, evaluate
from .full_grid import streams
from .leaf_report import paired, resample
from .paired import export
from .quality_cases import study
from .route_inputs import COMPLETE, math_tables
from .scale_effects import collect

# The primary tests use the same 31-position draft with one common feedback rule.
PRIMARY = {("spine", "mixed", 31, 128), ("spine", "math", 31, COMPLETE)}
GROUPS = PRIMARY | {("spine", "mixed", 15, 128), ("spine", "math", 15, 128),
                    ("spine", "math", 31, 128), ("compact", "math", 7, COMPLETE)}
FIELDS = ("model", "group", "depth", "cap")
METRICS = ("calls", "use_half", "switches", "half_longer", "original_longer",
           "credit", "delayed", "saved", "added", "hindsight", "stop_early", "stop_one")


def summarize(group, rows):
    info = dict(zip(FIELDS, group, strict=True))
    mixed = info["group"] == "mixed"
    n, bands = (30, 10) if mixed else (24, 4)
    slots = {(x["policy"], x["index"]): x for x in rows}
    if (group not in GROUPS or len(rows) != len(slots)
            or set(slots) != {(p, i) for p in POLICIES for i in range(n)}):
        raise ValueError("Incomplete policy panel")
    for (method, i), row in slots.items():
        b = slots["original", i]
        if (row["stratum"] != i%bands or any(row[k] != v for k,v in info.items())
                or any(row[k] != b[k] for k in ("length", "stop_one", "stop_early", "hindsight"))
                or b["calls"]-row["calls"] != row["saved"]-row["added"]
                or not row["hindsight"] <= row["calls"] < row["length"]
                or not 0 <= row["use_half"] <= row["calls"]
                or row["half_longer"]+row["original_longer"] > row["calls"]):
            raise ValueError("Inconsistent paired routes")
    weights = resample([i%bands for i in range(n)])
    clusters = resample([0]*bands)
    totals, contrasts, counts = [], [], {}
    for method in POLICIES:
        part = [slots[method, i] for i in range(n)]
        counts[method] = np.array([r["calls"] for r in part])
        totals.append(dict(**info, policy=method, replies=n,
                           **{k: sum(r[k] for r in part) for k in METRICS},
                           peak=max(r["peak"] for r in part)))
    for control in POLICIES:
        if control == "credit":
            continue
        a,b = counts[control],counts["credit"]
        lo,hi = "", ""
        if mixed:
            v = paired(a.reshape(-1,bands).sum(0), b.reshape(-1,bands).sum(0), clusters)
            lo,hi = v["low"],v["high"]
        contrasts.append(dict(**info, control=control, candidate="credit",
            primary=int(group in PRIMARY and control in ("original", "half")),
            baseline=int(a.sum()), calls=int(b.sum()), **paired(a, b, weights),
            source_low=lo, source_high=hi, break_even_ratio=a.sum()/b.sum()))
    return totals, contrasts


def run(args):
    groups = defaultdict(list)

    def add(model, name, depth, cap, index, stratum, answer, table, expected):
        tag = model, name, depth, cap
        if table["scores"].shape[1] != depth or not 1 < len(answer) <= cap:
            raise ValueError("Wrong proposal depth or answer length")
        meta = dict(zip(FIELDS, tag, strict=True))
        for r in evaluate(table, answer, expected):
            groups[tag].append(dict(**meta, index=index, stratum=stratum, length=len(answer), **r))

    def emit(meta, y, t, values):
        for record in values:
            d = record["width"]
            if d == record["depth"]:
                add("spine", meta["group"], d, 128, meta["index"], meta["stratum"],
                    y, t[str(d)], record)

    _, _, source = collect(args, on_checked=emit)
    print("CHECKED", list(groups), flush=True)
    answers = streams(study(args))
    math_args = argparse.Namespace(**{**vars(args), "grids": args.math})
    tables, receipt = math_tables(math_args)
    for model, depth in (("spine", 31), ("compact", 7)):
        for item in tables[model, COMPLETE]:
            add(model, "math", depth, COMPLETE, item.key, int(item.stratum),
                answers[item.key][1], item.table, item.limits)
    if set(groups) != GROUPS:
        raise ValueError("Unexpected experiment groups")
    data = dict(cases=[], totals=[], pairs=[])
    for tag, rows in sorted(groups.items()):
        data["cases"].extend(sorted(rows, key=lambda r: (r["index"],r["policy"])))
        totals, comparisons = summarize(tag, rows)
        data["totals"].extend(totals)
        data["pairs"].extend(comparisons)
        print("CALLS", tag, {r["policy"]:r["calls"] for r in totals}, flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, rows in data.items():
        f = args.out/(name+".csv")
        f.write_text(export(rows))
        files[name] = dict(sha256=sha_file(f), rows=len(rows))
    write_json(args.out/"complete.json", dict(release=os.environ["REUSE_COMMIT"],
               job=os.environ["SLURM_JOB_ID"], scale=source, math=receipt, files=files,
               seed=20261213, draws=10000, trial="deferred-progress-v1"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "study", "reference", "transfer", "grids", "math", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(parser.parse_args())
