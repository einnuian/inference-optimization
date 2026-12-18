"""Separate the effects of score scaling, search depth, and computing more positions.

Use 31 candidate nodes for every tree. The primary comparison changes the
ranking of one fixed proposal. Each estimate resamples complete prompts
within source or length quartile. A second calculation resamples sources.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from ..candidate_retention import sha_file, write_json
from .artifacts import digest, snapshot
from .discount import RULES
from .leaf_report import paired, resample
from .paired import export
from .peers import catalog
from .route_inputs import load_payload, math_audit, verified_part
from .route_study import checked_grid, limits
from .scale_grid import N, PARTS, PASS_SHA, TRACE_SHA, TRIAL, changes, choose, requests

RELEASE = "00b2fd1ee42d53f1fe26fcfbc34b5bc5f6a2c31c"
SHAPES = ((15, 15), (31, 15), (31, 23), (31, 31))


def inspect(meta, answer, row, tables):
    if set(tables) != {"15", "31"} or set(row["audit"]) != set(tables):
        raise ValueError("Missing paired passes")
    out = []
    for width, depth in SHAPES:
        t = tables[str(width)]
        t = checked_grid({k: v[:, :depth] for k, v in t.items()}, answer, depth)
        totals = limits(t, N)
        if depth == width:
            a = dict(routes=row["audit"][str(width)], departures=row["teacher"]["departures"])
            audit = math_audit(dict(audit=a), totals, len(answer))
            if any(not r["same_route"] or any(r["differences"].values())
                   for r in audit["routes"].values()):
                raise ValueError("A live route changed. Investigate before pooling.")
        out.append(dict(**meta, width=width, depth=depth, **totals))
    delta = changes(tables["15"], tables["31"])
    if row["changes"] != delta:
        raise ValueError("Changed position comparisons")
    return out, dict(**meta, departures=len(row["teacher"]["departures"]), **delta)


def collect(args, *, on_checked=None):
    samples = requests(args, snapshot(args.root))
    sig = dict(trial=TRIAL, plan=digest(samples), mixed=[TRACE_SHA, PASS_SHA], release=RELEASE,
               threads=16, weights=catalog()["models"]["dspine"]["revision"])
    results, audit, receipts = [], [], []
    for part in range(PARTS):
        d = args.grids/f"part-{part:02}"
        group = choose(samples, part)
        receipt, rows = verified_part(d, "studies.jsonl", len(group))
        if (receipt["count"] != len(rows) or
                any(receipt["protocol"][k] != v for k, v in sig.items())):
            raise ValueError("Wrong protocol, samples or source")
        receipts.append(receipt)
        for (i, cohort, stratum, p, y), row in zip(group, rows, strict=True):
            meta = dict(index=i, group=cohort, stratum=stratum, length=len(y))
            expected = dict(**meta, prompt=digest(p), answer=digest(y))
            if any(row[k] != v for k, v in expected.items()):
                raise ValueError("Wrong or duplicated prompt")
            t = load_payload(d/f"{cohort}-{i:02}.pt", row["sha256"], digest(p), digest(y))
            values, checks = inspect(meta, y, row, t)
            if on_checked is not None:
                on_checked(meta, y, t, values)
            results.extend(values)
            audit.append(checks)
    return results, audit, receipts


def pairs():
    for shape in SHAPES:
        for rule in ("chain", "half", "fixed", "confidence", "choose_two", "choose_four", "choose_shortlist"):
            yield (*shape, "original"), (*shape, rule)
    for rule in ("chain", *RULES):
        for a, b in [(0, 1), (1, 2), (2, 3), (1, 3), (0, 3)]:
            yield (*SHAPES[a], rule), (*SHAPES[b], rule)


def compare(group, cohort):
    n, bands = {"mixed": (30, 10), "math": (24, 4)}[group]
    cases = {(v["width"], v["depth"], v["index"]): v for v in cohort}
    if len(cases) != len(cohort) or set(cases) != {(*s, i) for s in SHAPES for i in range(n)}:
        raise ValueError("Missing, extra or repeated measurement")
    for (w, d, i), row in cases.items():
        if (row["group"] != group or row["stratum"] != i%bands or
                row["length"] != cases[15, 15, i]["length"]):
            raise ValueError("Mismatched answers")
    weights = resample([i%bands for i in range(n)])
    clusters = resample([0]*bands)
    for x, y in pairs():
        def values(cell):
            w, d, k = cell
            return np.array([cases[w, d, i][k] for i in range(n)])
        a, b = values(x), values(y)
        summary = paired(a, b, weights)
        low, high = "", ""
        if group == "mixed":
            c = paired(a.reshape(-1, bands).sum(0), b.reshape(-1, bands).sum(0), clusters)
            low, high = c["low"], c["high"]
        yield dict(group=group, before="-".join(map(str, x)), after="-".join(map(str, y)),
                   reference=int(a.sum()), proposed=int(b.sum()), **summary,
                   source_low=low, source_high=high)


def run(args):
    rows, audit, receipts = collect(args)
    summary = [x for k in ("mixed", "math") for x in compare(k, [r for r in rows if r["group"] == k])]
    args.out.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, values in (("counts", rows), ("checks", audit), ("pairs", summary)):
        f = args.out/(name+".csv")
        f.write_text(export(values))
        files[name] = dict(sha256=sha_file(f), rows=len(values))
    write_json(args.out/"complete.json", dict(release=os.environ["REUSE_COMMIT"], source=receipts,
               job=os.environ["SLURM_JOB_ID"], files=files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("root", "reference", "transfer", "grids", "out"):
        parser.add_argument("--"+key, required=True, type=Path)
    run(parser.parse_args())
