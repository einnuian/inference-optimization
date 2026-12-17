"""Cross grouped projections with fused cache writes on whole greedy Qwen requests."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import device_info, digest, panel, read, snapshot, source, target_model
from .graphdraft import prepare
from .grouped_qwen import CacheQwen
from .joint import order_for
from .paired import export
from .pilot import append, run_one
from .rivals import load_rival
from .summarize import checked_lines
from .verify_latency import (SCHEMES, TREE, check_linear, create, prepare_prefix,
                             select, warm_sequences)

POLICIES = ("serial", "graph-15", "graph-tree-best31-flex-shared", TREE)
SCHEMES_ALL = {**SCHEMES, "cache": CacheQwen}
PAIRS = (("original", "cache"), ("original", "grouped"), ("original", "fused"),
         ("grouped", "fused"), ("cache", "fused"))
METHODS = tuple((s, p) for p in POLICIES for s in SCHEMES_ALL)
CAP = 128


def plan(labels):
    """Reverse both the prompt order and the within-prompt order for repeat two."""
    for rep in (0, 1):
        for label in labels if not rep else reversed(labels):
            for scheme, policy in order_for(METHODS, label, rep):
                yield rep, label, scheme, policy


def summarize(rows, labels):
    if len(set(labels)) != len(labels) or len(labels) != 10:
        raise ValueError("Require one prompt from each of ten sources")
    outputs, traces, elapsed, calls, caps = {}, {}, {}, {}, {}
    for x, spec in zip(rows, plan(labels), strict=True):
        rep, label, scheme, policy = spec
        if ((x["repeat"], x["prompt"], x["scheme"], x["policy"]) != spec
                or not 0 < x["seconds"] < np.inf or not 1 <= x["length"] <= CAP
                or x["length"] < CAP and not x["stopped"]):
            raise ValueError("Invalid request, output or execution order")
        if (any(type(x[k]) is not int or x[k] < 0 for k in ("rounds", "accepted", "length"))
                or x["length"] > 1 and not x["rounds"]
                or not x["rounds"] <= x["length"]-1 <= x["rounds"]+x["accepted"] <= x["length"]):
            raise ValueError("Invalid token accounting")
        if policy == "serial" and (x["rounds"] != x["length"]-1 or x["accepted"] != 0):
            raise ValueError("Incorrect serial reference")
        output = x["output"], x["length"], x["stopped"]
        if outputs.setdefault(label, output) != output:
            raise ValueError("Qwen output changed")
        trace = x["trace"], x["rounds"], x["accepted"]
        if traces.setdefault((label, policy), trace) != trace:
            raise ValueError("Verification path changed at fixed proposal policy")
        key = scheme, policy, label
        elapsed[key] = elapsed.get(key, 0.)+x["seconds"]
        calls[key] = calls.get(key, 0)+x["rounds"]
        caps[label] = not x["stopped"]
    tokens = 2*sum(v[1] for v in outputs.values())
    totals, times = [], {}
    for scheme, policy in METHODS:
        seconds = np.asarray([elapsed[scheme, policy, x] for x in labels])
        times[scheme, policy] = seconds
        t = float(seconds.sum())
        totals.append(dict(scheme=scheme, policy=policy, prompts=len(labels), tokens=tokens,
                           capped_prompts=sum(caps.values()), seconds=t, tokens_s=tokens/t,
                           gpu_seconds_per_1000=1000*t/tokens, rounds=sum(calls[scheme, policy, x] for x in labels)))
    contrasts = []
    for policy in POLICIES:
        for left, right in PAIRS:
            x, y = times[left, policy], times[right, policy]
            # With just one prompt per source, report all leave-one-source-out estimates.
            leave = 100*(1-(y.sum()-y)/(x.sum()-x))
            contrasts.append(dict(policy=policy, control=left, method=right, speedup=x.sum()/y.sum(),
                                  saved_pct=100*(1-y.sum()/x.sum()), faster=int((x > y).sum()),
                                  leave_one_out_min=float(leave.min()), leave_one_out_max=float(leave.max())))
    return totals, contrasts


@torch.inference_mode()
def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    identity = device_info(args.gpu)
    source(args.root)
    path = snapshot(args.root)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    warm, cases = panel(path, 30, CAP, device="cuda")
    eos = set(read(path/"generation_config.json")["eos_token_id"])
    net = target_model(path, disable_mmap=True)
    checks = dict(linear=check_linear(net))
    decoders = {k: create(net, cls) for k, cls in SCHEMES_ALL.items()}
    weights, identity["dspine"] = load_rival(args.root, "dspine", net)
    drafts = prepare(weights, "dspine", POLICIES[1:], decoders["original"])
    checks["answers"] = warm_sequences(decoders, drafts, warm, eos, policies=POLICIES)
    checks["prefixes"] = []
    for name, prompt in select(cases):
        prepare_prefix(decoders, drafts, prompt)
        checks["prefixes"].append([name, prompt.size(1)])
    write_json(args.out/"checks.json", checks)
    print("REQUEST CHECKS", len(checks["linear"]), len(checks["answers"]), checks["prefixes"], flush=True)
    inputs = dict(cases[:10])
    labels = list(inputs)
    file = args.out/"requests.jsonl"
    with file.open("x") as stream:
        for rep, label, scheme, policy in plan(labels):
            rec = run_one(decoders[scheme], drafts.get(policy), policy, inputs[label], CAP, eos)
            append(stream, dict(repeat=rep, prompt=label, scheme=scheme, policy=policy,
                   length=len(rec["ids"]), stopped=rec["ids"][-1] in eos, output=digest(rec["ids"]),
                   trace=digest(rec["events"]), seconds=rec["seconds"], accepted=rec["accepted"],
                   rounds=rec["rounds"]))
    h = sha_file(file)
    totals, contrasts = summarize(checked_lines(file, h), labels)
    files = {}
    for key, values in (("totals", totals), ("comparisons", contrasts)):
        dest = args.out/(key+".csv")
        dest.write_text(export(values))
        files[key] = sha_file(dest)
    write_json(args.out/"complete.json", dict(identity=identity, checks=sha_file(args.out/"checks.json"),
               labels=labels, sha256=h, files=files, peak_bytes=torch.cuda.max_memory_allocated()))
    for row in contrasts:
        print("REQUEST", row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--gpu", required=True, choices=("A6000", "L40", "L40S"))
    run(parser.parse_args())
