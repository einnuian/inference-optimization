"""Analyze one allocation at a time. Report raw timing even if greedy IDs drift."""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import product
import json
import math
from pathlib import Path
import random
import statistics

from ..candidate_retention import sha_file
from .tree_shapes import TREE_SHAPES
from .temperature import SETTINGS, validate_checks


def read(file):
    return json.loads(Path(file).read_text())


def checked_lines(path, expected):
    if sha_file(path) != expected:
        raise ValueError(f"Changed evidence in {path.name}")
    return [json.loads(line) for line in path.read_text().splitlines()]


def check(row, cap):
    n, ids, seconds = row["count"], row["ids"], row["seconds"]
    if len(ids) != n or not 1 <= n <= cap or seconds <= 0 or not math.isfinite(seconds):
        raise ValueError("Invalid token or time accounting")
    events = row["events"]
    if row["key"] == "target":
        if events or row["rounds"] != n-1 or row["reused"] or row["accepted"]:
            raise ValueError("Invalid serial measurements")
        return
    if row["rounds"] != len(events) or sum(e[2] for e in events) != n-1:
        raise ValueError("Wrong round count")
    if row["reused"] != sum(e[3] for e in events) or row["accepted"] != sum(e[1] for e in events):
        raise ValueError("Invalid totals")
    prev = None
    key, policy = row["key"], row["policy"]
    tree = TREE_SHAPES.get(policy) if key == "dspark" or key.startswith("compact") else None
    if key == "dspine" and policy in ("graph-tree-best31-shared", "graph-tree-best31-flex-shared",
                                      "graph-tree-branch31-segments"):
        tree = ("best", 31, 15)
    if (key, policy) in SETTINGS:
        arm = SETTINGS[key, policy]
        tree = ("best", arm.nodes, arm.depth)
    for j, (k, a, d, u) in enumerate(events):
        empty = (k == 0 and row["key"] == "dspark" and not u
                 and row["policy"].endswith(("-half", "-schedule")))
        valid = k == tree[1] and not u if tree else empty or 1 <= k <= 15
        depth = min(k, tree[2]) if tree else min(k, 15)
        if not (valid and 0 <= a <= depth and 1 <= d <= depth+1 and d-a in (0, 1)
                and u in (0, 1) and (a < d or j == len(events)-1)):
            raise ValueError("Invalid accepted prefix")
        if u and (prev is None or prev[3] or k != prev[0]-prev[2] or row["policy"] == "fresh"):
            raise ValueError("Invalid skipped pass")
        prev = (k, a, d, u)


def parse(rows, cap):
    data = defaultdict(dict)
    for row in rows:
        check(row, cap)
        arm = row["key"] + "/" + row["policy"]
        k = row["prompt"], row["repeat"]
        if k in data[arm]:
            raise ValueError(f"Duplicate timed request in {arm}")
        data[arm][k] = row
    return dict(data)


def rate(rows):
    return sum(r["count"] for r in rows) / sum(r["seconds"] for r in rows)


def drift(ids, test):
    for i, (x, y) in enumerate(zip(ids, test)):
        if x != y:
            return i
    return min(len(ids), len(test)) if len(ids) != len(test) else None


def compare(trial, base, n_boot=4000):
    """Pair by prompt and repeat, bootstrap independent prompts with all repeats together."""
    if set(trial) != set(base) or not trial:
        raise ValueError("Mismatched timing sets")
    grouped = defaultdict(lambda: [0, 0., 0, 0.])
    wrong = {}
    for key, r in trial.items():
        s = base[key]
        if r.get("prompt_tokens") != s.get("prompt_tokens"):
            raise ValueError("Different input lengths")
        delta = drift(s["ids"], r["ids"])
        if delta is not None:
            wrong[key] = delta
        g = grouped[key[0]]
        for i, x in enumerate([r["count"], r["seconds"], s["count"], s["seconds"]]):
            g[i] += x
    values = list(grouped.values())
    def factor(entries):
        n, t, m, u = map(sum, zip(*entries))
        return n * u / (m * t)
    rng = random.Random(20261211)
    ratios = sorted(factor(rng.choices(values, k=len(values))) for _ in range(n_boot))
    ratio = factor(values)
    return dict(raw_rate_ratio=ratio, gpu_time_change_pct=100*(1/ratio-1),
                prompts=len(values), paired=len(trial), same_ids=len(trial)-len(wrong),
                same_prompt_ids=len(values)-len({k[0] for k in wrong}),
                first_drift_zero_based=min(wrong.values(), default=None),
                faster_prompts=sum(factor([v]) > 1. for v in values),
                prompt_bootstrap=[ratios[int(n_boot*.025)], ratios[int(n_boot*.975)]],
                all_ids_match=not wrong)


def statistics_for(arm):
    rows = list(arm.values())
    events = [e for r in rows for e in r["events"]]
    reuse = [e for e in events if e[3]]
    n = sum(r["count"] for r in rows)
    s = sum(r["seconds"] for r in rows)
    rounds = sum(r["rounds"] for r in rows)
    repeatable = defaultdict(set)
    for r in rows:
        repeatable[r["prompt"]].add(tuple(r["ids"]))
    return dict(ids_stable=all(len(x) == 1 for x in repeatable.values()),
                requests=len(rows), tokens=n, seconds=s, tokens_per_second=n/s,
                gpu_seconds_per_1000=1000*s/n, rounds=rounds,
                mean_progress=(n-len(rows))/rounds if rounds else None,
                fresh_passes=len(events)-len(reuse), reused=len(reuse),
                delivered_on_reuse=sum(x[2] for x in reuse),
                first_hits=sum(x[1] > 0 for x in events),
                reused_first_hits=sum(x[1] > 0 for x in reuse),
                reused_fraction=len(reuse)/rounds if rounds else 0.,
                total_accepted=sum(e[1] for e in events),
                total_proposed=sum(e[0] for e in events),
                anchor_only=sum(e[0] == 0 for e in events),
                median_seconds=statistics.median(r["seconds"] for r in rows))


def analyze(rows, expected, count, reps, cap, checks=()):
    arms = parse(rows, cap)
    if set(arms) != set(expected):
        raise ValueError("Incomplete set of comparison methods")
    serial = arms["target/serial"]
    prompts = {p for p, _ in serial}
    if len(prompts) != count or set(serial) != set(product(prompts, range(reps))):
        raise ValueError("Missing serial controls")
    overview = {}
    for name, arm in arms.items():
        item = statistics_for(arm)
        item["vs_serial"] = compare(arm, serial)
        if not name.startswith("target/"):
            fresh = name.split("/")[0]+"/fresh"
            if fresh in arms:
                item["vs_fresh"] = compare(arm, arms[fresh])
            for other in ("dspark/fresh", "dflash-deepspec/fresh"):
                if other in arms:
                    item["vs_"+other.split("/")[0]] = compare(arm, arms[other])
        overview[name] = item
    out = {"by_method": overview}
    if checks:
        tail = [r for r in checks if r["policy"] == "end-control"]
        if len(tail) != count or {r["prompt"] for r in tail} != prompts:
            raise ValueError("Missing final serial repeat")
        for r in tail:
            check(r, cap)
        out["serial_end_over_start"] = rate(tail)/rate(list(serial.values()))
        out["serial_end_same_ids"] = sum(r["ids"] == serial[r["prompt"], 0]["ids"] for r in tail)
    return out


def summarize(folder):
    folder = Path(folder)
    ready = folder / "evaluated.json"
    if ready.exists():
        ev = read(ready)
        info = ev["gpu"]
        if ev["selected_sha256"] != read(folder / "trained.json")["selected_sha256"]:
            raise ValueError("Development evaluation used different weights")
        timed = checked_lines(folder / ev["file"], ev["sha256"])
        methods = ("target/serial", "compact/fresh", "compact/repair", "compact/supported")
        out = analyze(timed, methods, 10, 2, 128)
    else:
        info = read(folder / "identity.json")
        ev = read(folder / "receipt.json")
        if ev["status"] != "measured" or ev["errors"]:
            raise ValueError("Incomplete run")
        timed = checked_lines(folder / "results.jsonl", ev["results_sha256"])
        audit = checked_lines(folder / "audits.jsonl", ev["checks_sha256"])
        validate_checks(info, ev)
        methods = [k+"/"+p for k, policies in info["groups"] for p in policies]
        out = analyze(timed, methods, info["count"], info["repeats"], info["cap"], audit)
    out["allocation"] = {k: info[k] for k in ["gpu", "uuid", "slurm", "release", "target"]}
    return out


def table(report):
    print("Method                       tok/s  GPU-s/k  IDs/AR   tok/pass  reuse    raw/AR  raw/fresh")
    for k, d in report["by_method"].items():
        ar = d["vs_serial"]
        relative = f"{d['vs_fresh']['raw_rate_ratio']:9.4f}" if "vs_fresh" in d else ""
        print(f"{k:<27} {d['tokens_per_second']:6.2f}  {d['gpu_seconds_per_1000']:7.3f} "
              f" {ar['same_ids']:>3}/{ar['paired']:<4}  {d['mean_progress'] or 0:5.3f}"
              f" {d['reused']:7}   {ar['raw_rate_ratio']:7.4f} {relative}")
    if "serial_end_over_start" in report:
        print("Serial end/start throughput", round(report["serial_end_over_start"], 4),
              "stable prompts", report["serial_end_same_ids"])
    print("Ratios describe observed throughput. Any ID mismatch prevents an exact-output claim.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    summary = summarize(args.folder)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        table(summary)
