"""Measure the effect of each vocabulary rule on the same recorded paths."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from ..candidate_retention import sha_file
from ..native_export_contract import TARGET
from .artifacts import PANEL_SHA, read
from .extension import visits
from .forecast_replay import FULL, MODES
from .forecast_vocab import CORE, RULES
from .grid import PASS_SHA
from .narrow import ORDER_SHA
from .paired import export
from .peers import catalog
from .summarize import checked_lines
from .train import DATA_SHA
from .trajectory import TRACE_SHA

RELEASE = "8b247dd4653cf4aa30a8f1aa5c09dfd898d1a55e"
PRIOR = "4f39e74cae3872f403c305a06f562e9617e341d5f194c13fd36a4d5b65d12cd9"
LABELS = ("chain", "restricted", "best")
PRIMARY = (23, "best", 32768, "combined", "first")
KEY = ("case", "protocol", "depth", "vocabulary", "size", "search")


def scenarios(historical):
    return [FULL]+([("fixed", 32768)] if historical else [(m, k) for k in CORE for m in RULES])


def check(r):
    k, name, n = r["size"], r["vocabulary"], r["starts"]
    if ((r["protocol"], r["depth"]) not in MODES or (name, k) not in scenarios(r["protocol"] == "historical")
            or r["search"] not in LABELS or type(n) is not int or not 1 <= n <= 127):
        raise ValueError("Unexpected vocabulary, panel or number of starts")
    route, miss = r["advances"], r["unavailable"]
    if (len(route) != n or any(type(x) is not int or not 1 <= x <= min(n-i, r["depth"]+1)
                               for i, x in enumerate(route)) or len(visits(route)) != r["calls"]
            or miss != sorted(set(miss)) or len(miss) != r["missing"]
            or any(type(i) is not int or not 0 <= i < n or route[i] != 1 for i in miss)
            or (name != "fixed" and 0 in miss) or not 0 <= r["changed_lists"] <= n):
        raise ValueError("Trace does not reproduce reported calls or missing tokens")
    full = r["calls"] if name == "full" else int(name != "fixed")
    if ((name == "full" and (miss or r["changed_lists"])) or r["full_calls"] != full or
            r["projected_rows"] != full*151936+(r["calls"]-full)*k):
        raise ValueError("Projection count differs from the proposed policy")


def load(folder, transfer):
    m = read(folder/"study.json")
    cases = range(11, 31) if transfer else range(1, 11)
    if (m["release"] != RELEASE or m["platform"]["threads"] != 16 or m["target"] != TARGET
            or m["order"] != ORDER_SHA or m["training"] != DATA_SHA or m["panel"] != PANEL_SHA
            or m["sizes"] != list(CORE) or m["protocol"] != [list(x) for x in MODES]
            or m["reference"] != (PASS_SHA if transfer else TRACE_SHA)
            or m["dspine"] != catalog()["models"]["dspine"]["revision"]
            or len(m["samples"]) != len(cases) or len(set(m["samples"])) != len(cases)
            or m["counts"] != sha_file(folder/"counts.csv")):
        raise ValueError("Changed vocabulary experiment or panel")
    rows = checked_lines(folder/"advances.jsonl", m["advances"])
    expected = [(i, p, d, v, k, rule) for i in cases for p, d in MODES
                for v, k in scenarios(p == "historical") for rule in LABELS]
    if [tuple(r[key] for key in KEY) for r in rows] != expected:
        raise ValueError("Missing or duplicated case, search or capacity")
    flat = []
    indexed, lengths, lists = {}, {}, {}
    for r in rows:
        check(r)
        case, p, d, v, k, rule = (r[key] for key in KEY)
        indexed[case, p, d, v, k, rule] = r
        signature = r["unavailable"], r["changed_lists"]
        if (lengths.setdefault(case, r["starts"]) != r["starts"]
                or lists.setdefault((case, p, d, v, k), signature) != signature):
            raise ValueError("Reference or list changed across policies")
        if v not in ("fixed", "full"):
            base = indexed[case, p, d, FULL[0], FULL[1], rule]
            if base["advances"][0] != r["advances"][0]:
                raise ValueError("The supposed full first pass used another vocabulary")
        if v == "first":
            fixed = indexed[case, p, d, "fixed", k, rule]
            if (r["advances"][1:] != fixed["advances"][1:]
                    or r["unavailable"] != [i for i in fixed["unavailable"] if i]):
                raise ValueError("Frequency control changed after the first pass")
        flat.append({x: r[x] for x in ("case", "protocol", "depth", "vocabulary", "size", "search",
                                      "starts", "missing", "changed_lists", "calls", "full_calls", "projected_rows")})
    if sum(lengths.values()) != (2053 if transfer else 1064) or export(flat) != (folder/"counts.csv").read_text():
        raise ValueError("Different number of positions or summary columns")
    return flat


def reproduction(rows, source):
    if sha_file(source) != PRIOR:
        raise ValueError("Expected the original ten-prompt vocabulary data")
    with source.open() as inp:
        before = {(int(v["prompt"]), v["method"], int(v["k"])): v for v in csv.DictReader(inp)
                  if v["model"] == "dspine" and (v["method"], int(v["k"])) in scenarios(True)}
    result = []
    for r in rows:
        if r["protocol"] == "historical" and r["case"] <= 10 and r["search"] != "best":
            v = before[r["case"], r["vocabulary"], r["size"]]
            n = int(v["chain" if r["search"] == "chain" else "tree31"])
            if int(v["starts"])-int(v["available"]) != r["missing"] or int(v["starts"]) != r["starts"]:
                raise ValueError("Changed frequency list, reference or anchor positions")
            result.append({**{key: r[key] for key in KEY}, "prior": n, "current": r["calls"],
                           "difference": r["calls"]-n})
    if len(result) != 40:
        raise ValueError("Incomplete reproduction")
    return result


def effects(rows):
    """Resample all prompts from a benchmark together, using the published order."""
    index = {tuple(r[key] for key in KEY): r for r in rows}
    draws = np.random.default_rng(20261213).integers(0, 10, (10000, 10))
    results = []
    for panel, cases in (("ten", range(1, 11)), ("twenty", range(11, 31)), ("pooled", range(1, 31))):
        for depth in (15, 23):
            for rule in LABELS:
                for v, k in scenarios(False)[1:]:
                    sides = [FULL] + ([("first", k)] if v not in ("first", "fixed") else [])
                    for ref, size in sides:
                        def group(method, width):
                            return [index[i, "prompt", depth, method, width, rule] for i in cases]
                        current, compare = group(v, k), group(ref, size)
                        a, b = [np.array([r["calls"] for r in side]) for side in (current, compare)]
                        x, y = [c.reshape(-1, 10).sum(0)[draws].sum(1) for c in (a, b)]
                        low, high = np.quantile(1-x/y, [.025, .975])
                        results.append(dict(primary=int(panel == "pooled" and (depth, rule, k, v, ref) == PRIMARY),
                                            panel=panel, depth=depth, search=rule, size=k, vocabulary=v,
                                            baseline=ref, cases=len(cases), groups=10, calls=a.sum(),
                                            reference_calls=b.sum(), saved_fraction=1-a.sum()/b.sum(),
                                            low=low, high=high, fewer=(a < b).sum(), more=(a > b).sum(),
                                            missing=sum(r["missing"] for r in current),
                                            projected_rows=sum(r["projected_rows"] for r in current)))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("ten", "twenty", "original", "out"):
        parser.add_argument("--"+k, type=Path, required=True)
    args = parser.parse_args()
    rows = load(args.ten, False)+load(args.twenty, True)
    tables = dict(counts=rows, replication=reproduction(rows, args.original), effects=effects(rows))
    args.out.mkdir(parents=True, exist_ok=False)
    for key, data in tables.items():
        (args.out/(key+".csv")).write_text(export(data))
