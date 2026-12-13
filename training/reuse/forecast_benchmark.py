"""Paired, complete generation with full Qwen and reduced DSpine projections."""
from __future__ import annotations

from contextlib import contextmanager
import math
import re
import time

import torch

from .adaptive_depth import LONG
from .artifacts import digest
from .cache_cost import PREFIXES
from .forecast_checks import ADVANCES, LENGTHS, POLICIES, forced, prepare, validate
from .forecast_vocab import RESERVE
from .grouped_qwen import CacheQwen
from .narrow import ORDER_SHA, training_ids
from .route_benchmark import FIXED
from .verify_latency import create, prepare_prefix


def bind(root, methods, checks, net, warm):
    """Use a common fused verifier. Force the same history before checking output columns."""
    original = methods["target", "serial"][0]
    if any(model is not original for model, _ in methods.values()):
        raise ValueError("Require one controlled verifier")
    target = create(net, CacheQwen)
    drafts = {p: methods["dspine", p][1] for p in FIXED}
    history = warm[0][1]
    prefixes = []
    for n in PREFIXES:
        prompt = history.repeat(1, 1+n//history.size(1))[:, :n].contiguous()
        prepare_prefix({"original": original, "packed": target}, drafts, prompt)
        prefixes.append(n)
    base = drafts[LONG]
    parts = base.model, base.refiner.base
    setup = []

    @contextmanager
    def measure(name):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        t = time.perf_counter()
        yield
        torch.cuda.synchronize()
        setup.append(dict(name=name, seconds=time.perf_counter()-t, before=before,
                          after=torch.cuda.memory_allocated(), peak=torch.cuda.max_memory_allocated()))

    with measure("frequency_order"):
        order = training_ids(root).to(history.device)
    control, policies = prepare(parts, target, target.capacity, order, capture=True, scope=measure)
    rows = []
    for (_, x), n in zip(warm, LENGTHS, strict=True):
        length = n+sum(ADVANCES)+1
        tokens = x.repeat(1, 1+length//x.size(1))[:, :length].contiguous()
        y = target(tokens, target.all_pos[None, :length], target.make_cache(), True, True, logits_to_keep=1)
        rows.extend(forced(control, policies, order, tokens, y.hidden_states, n))
    checks["forecast"] = dict(training=ORDER_SHA, prefixes=prefixes, setup=setup, comparisons=rows)
    validate_checks(checks)
    for key, (_, draft) in list(methods.items()):
        methods[key] = target, draft
    for name, policy in policies.items():
        methods["dspine", name] = target, policy


def validate_checks(checks):
    d = checks["forecast"]
    if (d["training"] != ORDER_SHA or d["prefixes"] != list(PREFIXES)
            or [r["name"] for r in d["setup"]] != ["frequency_order", LONG, *POLICIES]):
        raise ValueError("Missing training order, setup or fused verification checks")
    for r in d["setup"]:
        if (not 0 < r["seconds"] < math.inf or any(type(r[k]) is not int or not 0 < r[k] <= r["peak"]
                                                   for k in ("before", "after", "peak"))):
            raise ValueError("Invalid setup time or memory")
    validate(d["comparisons"])


def work(policy, n):
    """Matrix rows in one call, across all draft steps, and refreshed once per request."""
    rule, size = POLICIES[policy]
    full = int(n > 0 and rule != "fixed")
    refreshed = RESERVE if full and rule != "first" else 0
    return dict(full_calls=full, packed_calls=n-full, refreshed_rows=refreshed,
                projected_scores=23*(151936*full+size*(n-full)))


def evidence(policy, draft, events):
    """Collect request-level checks after synchronizing the timed answer."""
    if policy not in POLICIES:
        return {}
    cost = work(policy, len(events))
    fingerprint = None
    if events:
        if (draft.rounds != len(events) or draft.full_calls != cost["full_calls"]
                or not draft.pack.ready or (draft.rule, draft.size) != POLICIES[policy]):
            raise ValueError("Missing switch or wrong request vocabulary")
        fingerprint = digest(draft.pack.ids.tolist())
    return dict(verification=events, matrix=fingerprint, **cost)


def check_trajectory(row, policy):
    steps = row["verification"]
    n = row["rounds"]
    cost = work(policy, n)
    if (len(steps) != n or digest(steps) != row["trace"]
            or any(type(row[k]) is not int or row[k] != v for k, v in cost.items())
            or (not n and row["matrix"] is not None)
            or (n and not re.fullmatch("[0-9a-f]{64}", str(row["matrix"])))):
        raise ValueError("Invalid draft projection counts")
    for j, step in enumerate(steps):
        width, hits, advance, reused = step
        if (any(type(v) is not int for v in step) or width != 31 or reused
                or not 0 <= hits <= 23 or not 1 <= advance <= 24
                or (advance != hits+1 and not (j == n-1 and advance == hits))):
            raise ValueError("Invalid DSpine verification record")
    if sum(r[1] for r in steps) != row["accepted"] or sum(r[2] for r in steps) != len(row["ids"])-1:
        raise ValueError("Incomplete answer or inconsistent proposal count")


def validate_records(records, count):
    """Match the full controlled Qwen answer and keep native drift measurable."""
    fixed = {}
    for i in range(count):
        expected = records["target/serial"][0, i]["ids"]
        for name in ["target/serial"]+["dspine/"+p for p in (*FIXED, *POLICIES)]:
            policy = name.split("/")[1]
            baseline = None
            for rep in (0, 1):
                r = records[name][rep, i]
                if r["ids"] != expected or not re.fullmatch("[0-9a-f]{64}", r.get("trace", "")):
                    raise ValueError("Changed controlled answer or missing verification digest")
                if policy in POLICIES:
                    check_trajectory(r, policy)
                    rule, size = POLICIES[policy]
                    if r["rounds"] and rule in ("first", "fixed"):
                        if fixed.setdefault(size, r["matrix"]) != r["matrix"]:
                            raise ValueError("Frequency controls require identical matrices")
                signature = r["trace"], r["rounds"], r["accepted"], r.get("matrix")
                if baseline is not None and baseline != signature:
                    raise ValueError("Repeated request changed trajectory or vocabulary")
                baseline = signature
