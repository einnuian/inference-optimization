"""Paired inference comparisons from one verified, de-identified allocation.

Use the ten development sources as clusters. Rows numbered 1, 11 and 21
belong to the first source. Each bootstrap draw keeps both methods, all
repeats and every selected prompt in a source together.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import re

import numpy as np

from .paired import export

SERIAL = "target/serial"


def ratio(x, y, groups, trials=10000, seed=20261212):
    """Return sum(y)/sum(x), paired percentile interval and prompt wins."""
    labels, index = np.unique(groups, return_inverse=True)
    n = len(labels)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if (n < 2 or trials < 100 or x.shape != (len(index),) or x.shape != y.shape
            or not np.isfinite(x+y).all() or min(x) <= 0 or min(y) <= 0):
        raise ValueError("Use paired positive measurements from at least two groups")
    a = np.bincount(index, weights=x)
    b = np.bincount(index, weights=y)
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), size=trials)
    estimates = np.einsum("ig,g->i", weights, b)/np.einsum("ig,g->i", weights, a)
    lo, hi = np.quantile(estimates, [.025, .975])
    return dict(ratio=y.sum()/x.sum(), low=lo, high=hi, wins=int((x < y).sum()),
                ties=int((x == y).sum()), groups=n)


def parse(rows):
    data = defaultdict(dict)
    jobs = set()
    for row in rows:
        jobs.add(int(row["job"]))
        method = row["method"]
        key = int(row["prompt"]), int(row["repeat"])
        count, steps = int(row["output_tokens"]), int(row["verifier_steps"])
        elapsed = float(row["seconds"])
        same = tuple(int(row[s+"_same"]) for s in ("serial", "native"))
        if (key in data[method] or not re.fullmatch(r"[a-z0-9-]+/[a-z0-9-]+", method)
                or min(key) < 0 or not 0 <= steps < count or elapsed <= 0
                or not np.isfinite(elapsed) or not set(same) <= {0, 1}):
            raise ValueError("Duplicate or malformed timing measurement")
        data[method][key] = (count, steps, elapsed, *same)
    if len(jobs) != 1 or SERIAL not in data:
        raise ValueError("Use one allocation with a serial reference")
    ref = data[SERIAL]
    n = len({i for i, _ in ref})
    repeats = {j for _, j in ref}
    keys = {(i, j) for i in range(1, n+1) for j in range(len(repeats))}
    if n not in (10, 20, 30) or len(repeats) not in (2, 4) or ref.keys() != keys:
        raise ValueError("Incomplete timing panel")
    for k, (count, steps, _, same, _) in ref.items():
        if not same or steps != count-1 or count != ref[k[0], 0][0]:
            raise ValueError("Changed serial reference")
    for arm in data.values():
        if arm.keys() != keys or any(v[3] and v[0] != ref[k][0] for k, v in arm.items()):
            raise ValueError("Mismatched paired measurements")
    return jobs.pop(), dict(data)


def contrast(job, data, baseline, panel="all", trials=10000):
    if panel not in ("all", "first", "additional") or baseline not in data:
        raise ValueError("Missing reference or invalid panel")
    keys = sorted(k for k in data[SERIAL] if panel == "all" or (k[0] <= 10) == (panel == "first"))
    if not keys:
        raise ValueError("Empty panel")
    ids = sorted({k[0] for k in keys})
    sources = [(p-1) % 10 for p in ids]
    if len(set(sources)) != 10:
        raise ValueError("Ten benchmark sources are required")
    def observations(name):
        values = [data[name][k] for k in keys]
        n, rounds, seconds, same, native = map(sum, zip(*values))
        def per_prompt(j):
            return [sum(data[name][k][j] for k in keys if k[0] == p) for p in ids]
        summary = dict(job=job, panel=panel, method=name, prompts=len(ids), requests=len(keys),
                       serial_matches=same, native_matches=native, tokens=n, seconds=seconds,
                       tokens_per_second=n/seconds, gpu_seconds_per_1000=1000*seconds/n,
                       rounds=rounds, progress=(n-len(keys))/rounds if rounds else "",
                       effective_ms_per_round=1000*seconds/rounds if rounds else "")
        return summary, per_prompt(2)
    base, base_seconds = observations(baseline)
    if base["serial_matches"] != len(keys):
        raise ValueError("Reference diverged from serial decoding")
    result = []
    for name in sorted(data):
        s, seconds = observations(name)
        s.update(reference=baseline, speedup="", low="", high="", gpu_time_saved_pct="",
                 saved_low="", saved_high="", faster_prompts="", break_even_ratio="",
                 trials=trials, groups=len(set(sources)))
        if s["serial_matches"] == len(keys):
            cmp = ratio(seconds, base_seconds, sources, trials)
            def pct(v):
                return 100*(1-1/v)
            s.update(speedup=cmp["ratio"], low=cmp["low"], high=cmp["high"],
                     gpu_time_saved_pct=pct(cmp["ratio"]), saved_low=pct(cmp["low"]),
                     saved_high=pct(cmp["high"]), faster_prompts=cmp["wins"],
                     break_even_ratio=base["rounds"]/s["rounds"] if s["rounds"] else "")
        result.append(s)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--reference", default=SERIAL)
    parser.add_argument("--panel", choices=["all", "first", "additional"], default="all")
    args = parser.parse_args()
    with args.csv.open() as stream:
        job, data = parse(csv.DictReader(stream))
    print(export(contrast(job, data, args.reference, args.panel)), end="")


if __name__ == "__main__":
    main()
