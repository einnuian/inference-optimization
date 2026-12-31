"""Reconcile each request with serial Qwen before calculating group costs."""
from __future__ import annotations

import math

from .artifacts import digest
from .joint import order_for
from .native_panel import validate_ids
from .tree import audit_tree


def sequence(labels, methods):
    """Counterbalance exactly, including when the group or first request runs last."""
    if not labels or len(labels) % 4 or len(set(labels)) != len(labels) or not methods:
        raise ValueError("Use identified groups of four and at least one method")
    groups = []
    for i in range(0, len(labels), 4):
        quartet = list(range(i, i+4))
        groups.extend([[k] for k in quartet] + [quartet])
    schedule = [(group, name) for group in groups
                for name in order_for(methods, [labels[i] for i in group], 0)]
    for rep in (0, 1):
        for j, (group, name) in enumerate(schedule if rep == 0 else reversed(schedule)):
            yield rep, j, group, name


def record(data, key, result):
    rep, j, group, name = key
    return dict(repeat=rep, order=j, indices=group, method=name,
                prompts=digest([data["inputs"][i] for i in group]), **result)


def duration(x):
    return type(x) in (float, int) and 0 < x < math.inf


def verify(data, rows, serial, max_hits, *, by_load=False):
    """Check ordering, all clocks, visible tokens, draft advances and grouped calls."""
    expected = list(sequence(data["labels"], data["methods"]))
    if len(rows) != len(expected) or serial not in data["methods"]:
        raise ValueError("Incomplete schedule or missing reference")
    truth, traces = {}, {}
    for r, key in zip(rows, expected, strict=True):
        header = record(data, key, {})
        if any(r[k] != v for k, v in header.items()):
            raise ValueError("Changed method, ordering or prompt")
        indices, name = r["indices"], r["method"]
        if any(len(r[k]) != len(indices) for k in ("steps", "ids", "first", "ready")):
            raise ValueError("Incomplete group")
        if (not duration(r["seconds"]) or type(r["calls"]) is not int
                or r["calls"] != max(map(len, r["steps"]))):
            raise ValueError("Mismatched group clock or call count")
        if r["first"] != sorted(r["first"]):
            raise ValueError("Serial prefill timestamps have changed order")
        for i, first, ready, ids, steps in zip(indices, r["first"], r["ready"], r["ids"], r["steps"], strict=True):
            if not duration(first) or not duration(ready) or not first <= ready <= r["seconds"]:
                raise ValueError("Incomplete per-request clock")
            validate_ids(ids, data["cap"], data["eos"])
            if not steps and len(ids) != 1:
                raise ValueError("A prefill-only response contains one token")
            for j, event in enumerate(steps):
                k, h, n, reused = event
                if (any(type(x) is not int for x in event) or k != data["layouts"][name][0]-1
                        or reused != 0 or not 0 <= h <= min(k, max_hits[name])
                        or not 1 <= n <= h+1 or n < h or j+1 < len(steps) and n != h+1):
                    raise ValueError("Invalid verification step")
            if 1 + sum(s[2] for s in steps) != len(ids):
                raise ValueError("Incorrect total length")
            if name == serial and len(indices) == 1:
                if truth.setdefault(i, ids) != ids:
                    raise ArithmeticError(f"Serial target drifted for prompt {i}")
            trace_key = (name, i, len(indices)) if by_load else (name, i)
            if traces.setdefault(trace_key, steps) != steps:
                raise ArithmeticError(f"Verified advances changed for {name} on {i}")
    for r in rows:
        for i, ids in zip(r["indices"], r["ids"], strict=True):
            if truth[i] != ids:
                raise ArithmeticError(f"Answer diverged for {r['method']} on {i}")
    return [truth[i] for i in range(len(data["labels"]))], traces


def paths(data, records, truth, traces):
    """Reconstruct one full audit per method per prompt independently of the clocks."""
    expected = [(name, i) for name in data["methods"] for i in range(len(truth))]
    if [(row["method"], row["index"]) for row in records] != expected:
        raise ValueError("Incomplete audit coverage")
    for row in records:
        i, name = row["index"], row["method"]
        events = row["events"]
        if row["ids"] != truth[i] or [s[:4] for s in events] != traces[name, i]:
            raise ArithmeticError("Untimed reconstruction disagrees with the timed steps")
        for k, _, _, _, guesses, top, parents in events:
            if (any(type(t) is not int or not 0 <= t < 151936 for t in guesses+top)
                    or any(type(p) is not int or not 0 <= p <= j for j, p in enumerate(parents))
                    or len(set(zip(guesses, parents))) != k):
                raise ValueError("Invalid tree labels or topology")
            if not data["layouts"][name][1] and list(range(k)) != parents:
                raise ValueError("Linear proposals must form a single path")
        audit_tree(events, truth[i], data["eos"], data["cap"])


def summarize(data, rows, truth, grades):
    """Divide total time, including failures, by total correct answers over both passes."""
    if len(grades) != len(truth) or len(truth) != len(data["labels"]):
        raise ValueError("Expected one grade per serial response")
    correct = 2*grades.count("correct")
    tokens = 2*sum(map(len, truth))
    results = []
    for size in (1, 4):
        for name in data["methods"]:
            sample = [r for r in rows if r["method"] == name and len(r["indices"]) == size]
            if len(sample)*size != 2*len(truth):
                raise ValueError("Missing timing groups")
            elapsed = math.fsum(r["seconds"] for r in sample)
            results.append(dict(method=name, concurrency=size, requests=2*len(truth), tokens=tokens,
                                correct=correct, seconds=elapsed, tokens_s=tokens/elapsed,
                                gpu_s_per_1000_tokens=1000*elapsed/tokens,
                                gpu_s_per_correct=elapsed/correct if correct else None,
                                calls=sum(r["calls"] for r in sample),
                                first_s=math.fsum(sum(r["first"]) for r in sample)/(2*len(truth)),
                                ready_s=math.fsum(sum(r["ready"]) for r in sample)/(2*len(truth))))
    return results
