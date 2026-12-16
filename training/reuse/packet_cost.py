"""Charge each group once, retain every wrong answer and preserve process pairing."""
from __future__ import annotations

import math

import numpy as np

from .artifacts import digest
from .group_native import NATIVE, checked, order, warmups
from .packet_records import record

LABELS = {"correct", "wrong", "capped", "invalid_box", "no_box"}


def validate_native(data, method, phase, measured, warm):
    keys = order(data, method, phase)
    if len(keys) != len(measured) or len(warm) != 3:
        raise ValueError("Missing development requests or warmup")
    for x, result in zip(warmups(data["warm"]), warm, strict=True):
        checked(method, x, result, data["eos"], 64)
    for key, row in zip(keys, measured, strict=True):
        if any(row[k] != v for k, v in record(data, key, {}).items()):
            raise ValueError("Native request order or input digest changed")
        x = [data["inputs"][i] for i in row["indices"]]
        checked(method, x, row, data["eos"], data["cap"])


def reference(name, serial):
    return name.split("/")[0]+"/target" if name in NATIVE else serial


def grouped(data, rows, methods, grader):
    """Retain per-group clocks and token digests, including across repeats."""
    n, cells = len(data["labels"]), {}
    if not n or n%4 or len(set(methods)) != len(methods):
        raise ValueError("Invalid quartet count or repeated method")
    for r in rows:
        indices, method = tuple(r["indices"]), r["method"]
        k, rep = len(indices), r["repeat"]
        start = indices[0]
        if (k not in (1, 4) or start%k or indices != tuple(range(start, start+k))
                or len(r["ids"]) != k or not 0 < r["seconds"] < math.inf):
            raise ValueError("Changed group membership or time")
        key = method, rep, k, start
        if key in cells:
            raise ValueError("Repeated timing record")
        marks = [grader(i, seq) for i, seq in zip(indices, r["ids"], strict=True)]
        if not set(marks) <= LABELS:
            raise ValueError("Missing grades or unsupported task")
        cells[key] = dict(ids=[digest(x) for x in r["ids"]], seconds=r["seconds"],
                          tokens=sum(map(len, r["ids"])), correct=marks.count("correct"),
                          capped=marks.count("capped"), marks=marks, indices=indices,
                          first=r.get("first", r.get("internal_first")),
                          ready=r.get("ready", r.get("internal_elapsed")))
    expected = {(m, rep, k, i) for m in methods for rep in (0, 1)
                for k in (1, 4) for i in range(0, n, k)}
    if set(cells) != expected:
        raise ValueError("Incomplete method, phase or simultaneous group")
    return cells


def pct(xs, p):
    if any(t is None for t in xs):
        return None
    if not all(0 < t < math.inf for t in xs):
        raise ValueError("Invalid or missing per-response clock")
    return float(np.quantile(xs, p))


def counts(cells, key, serial):
    method, rep, width, start = key
    batch = cells[key]
    ref = reference(method, serial)
    same = cells[ref, rep, width, start]
    across = cells[serial, rep, width, start]
    other = cells[method, 1-rep, width, start]
    alone = [cells[method, rep, 1, i]["ids"][0] for i in batch["indices"]]
    def match(ids):
        return sum(x == y for x, y in zip(ids, batch["ids"], strict=True))
    own, base = batch["marks"], same["marks"]
    return dict(equal_target=match(same["ids"]), equal_controlled=match(across["ids"]),
                equal_repeat=match(other["ids"]), equal_single=match(alone),
                lost=sum(a != "correct" and b == "correct" for a, b in zip(own, base, strict=True)),
                gained=sum(a == "correct" and b != "correct" for a, b in zip(own, base, strict=True)))


def summarize(data, cells, methods, serial):
    n = data["count"]
    results = []
    for width in (1, 4):
        for method in methods:
            ids = [(method, rep, width, i) for rep in (0, 1) for i in range(0, n, width)]
            sample = [cells[k] for k in ids]
            other = [counts(cells, k, serial) for k in ids]
            stats = {f: sum(x[f] for x in other) for f in other[0]}
            sec = math.fsum(x["seconds"] for x in sample)
            tok = sum(x["tokens"] for x in sample)
            good = sum(x["correct"] for x in sample)
            clocks = {label: [t for x in sample for t in x[label]] for label in ("first", "ready")}
            latency = [x["seconds"] for x in sample for _ in x["indices"]]
            results.append(dict(method=method, concurrency=width, prompts=n, requests=2*n,
                                groups=len(ids), tokens=tok, seconds=sec, tokens_s=tok/sec,
                                gpu_s_1000=sec*1000/tok, correct=good,
                                gpu_s_correct=sec/good if good else None,
                                capped=sum(x["capped"] for x in sample), **stats,
                                return_p50=pct(latency, .5), return_p95=pct(latency, .95),
                                clock="internal" if method in NATIVE else "host",
                                first_p50=pct(clocks["first"], .5), first_p95=pct(clocks["first"], .95),
                                ready_p50=pct(clocks["ready"], .5), ready_p95=pct(clocks["ready"], .95)))
    return results


def contrasts(cells, count, serial, pairs):
    """Resample complete quartets at concurrency four. Preserve both repetitions."""
    if count not in (4, 24):
        raise ValueError("Unexpected development cohort")
    rng = np.random.default_rng(20261216)
    output = []
    for width in (1, 4):
        indices = range(0, count, width)
        n = len(indices)
        draws = np.zeros((10000, n), dtype=np.int64)
        groups = 4 if width == 1 else 1
        for j in range(groups):
            size = n//groups
            draws[:, j::groups] = rng.multinomial(size, [1/size]*size, 10000)
        for base, candidate in pairs:
            def metric(name, k):
                return np.asarray([sum(cells[name, p, width, i][k] for p in (0, 1)) for i in indices])
            def total(x):
                return np.einsum("ij,j->i", draws, x)
            a, b = metric(base, "seconds"), metric(candidate, "seconds")
            c, d = metric(base, "correct"), metric(candidate, "correct")
            same, repeat = True, True
            for i in indices:
                for p in (0, 1):
                    left = cells[base, p, width, i]["ids"]
                    right = cells[candidate, p, width, i]["ids"]
                    same &= left == right
                    for name in (base, candidate):
                        key = (name, p, width, i)
                        eq = counts(cells, key, serial)
                        repeat &= eq["equal_repeat"] == width and eq["equal_target"] == width
            lo = hi = cost_lo = cost_hi = gain = None
            if c.sum() and d.sum():
                gain = 100*(1-b.sum()*c.sum()/(a.sum()*d.sum()))
            if count == 24:
                lo, hi = np.quantile(100*total(a-b)/total(a), [.025, .975])
                if total(c).min() > 0 and total(d).min() > 0:
                    cost = 100*(1-total(b)*total(c)/(total(a)*total(d)))
                    cost_lo, cost_hi = np.quantile(cost, [.025, .975])
            output.append(dict(before=base, after=candidate, concurrency=width, units=n,
                               identical=bool(same), exact_references=bool(repeat),
                               elapsed_ratio=a.sum()/b.sum(), saved_pct=100*(1-b.sum()/a.sum()),
                               low=lo, high=hi, correct_cost_saved_pct=gain,
                               correct_cost_low=cost_lo, correct_cost_high=cost_hi,
                               exact_win=bool(same and repeat and lo is not None and lo > 0)))
    return output
