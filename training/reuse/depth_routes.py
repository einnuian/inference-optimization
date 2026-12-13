"""Probe additional DSpine candidates and a live switch on recorded answers.

The adaptive replay owns its bank and advances exclusively at its own check
boundaries. For the width comparison, all candidate counts within a fixed
depth use one grid at each visited start. The larger widths are CPU estimates.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from .adaptive_depth import AdaptiveDepth, LONG, SHORT, schedule
from .artifacts import digest, snapshot, source, target_model
from .best import reference
from .copy_tree import accepted
from .graphdraft import GraphTree
from .grid import PASS_SHA, transfer_rows
from .history_benchmark import explicit
from .peers import catalog
from .pilot import append
from .ranking_probe import walk
from .rivals import load_rival
from .summarize import checked_lines
from .trajectory import TRACE_SHA, references
from .transfer_probe import DEEP, MATH_RECORDS, math_inputs

WIDTHS = (15, 31, 47, 63)
DEPTHS = {15: SHORT, 23: LONG, 31: DEEP}
INPUTS = {"math": (8, MATH_RECORDS), "first": (10, TRACE_SHA), "additional": (20, PASS_SHA)}


def rank(draft, block):
    """Generate one nested family. The first 31 paths must match the live graph."""
    candidates, scores = draft.refiner.last_grid
    if scores.shape != (1, draft.width-1, 16, 16) or draft.refiner.divisor != 1:
        raise ValueError("Unexpected proposal")
    wide = reference(scores.float().log_softmax(-1), max(WIDTHS))
    paths = explicit(wide.tokens(candidates), wide)
    if paths[:31] != explicit(block.ids, draft.refiner.tree):
        raise ValueError("Extra candidates changed the reference tree")
    return paths


def gains(paths, truth, depth):
    if len(paths) != max(WIDTHS) or depth not in DEPTHS or not truth:
        raise ValueError("Invalid depth, paths or continuation")
    out = {w: min(len(truth), 1+accepted(paths[:w], truth)) for w in WIDTHS}
    if max(out.values()) > 1+depth:
        raise ValueError("Exceeded the proposal depth")
    return out


def replay(drafts, adaptive, prompt, answer, hidden):
    tokens = torch.tensor([prompt+answer])
    n = len(prompt)
    if not n or len(answer) < 2 or any(t.size(1) != tokens.size(1)-1 for t in hidden.values()):
        raise ValueError("Incomplete reference features")

    def output(a, b):
        return SimpleNamespace(hidden_states={i: t[:, a:b] for i, t in hidden.items()})

    def propose(draft, offset):
        start = n+offset
        if offset:
            draft.collect(output(draft.cursor, start), start-draft.cursor)
        else:
            draft.begin(tokens[:, :start+1], output(0, n), None, n)
        block, reused = draft.propose(tokens[:, :start+1], start)
        if reused or draft.cursor != start:
            raise ValueError("Inconsistent history")
        return block

    results = {}
    for depth, draft in drafts.items():
        def advance(offset):
            paths = rank(draft, propose(draft, offset))
            return gains(paths, answer[offset+1:], depth)
        paths = walk(len(answer), advance, policies=WIDTHS, limit=depth+1, cap=2048)
        for w in WIDTHS:
            results[f"d{depth}-w{w}"] = paths[w]

    steps = []
    position = 0
    while position < len(answer)-1:
        block = propose(adaptive, position)
        paths = explicit(block.ids, adaptive.refiner.tree)
        rest = answer[position+1:]
        step = min(len(rest), 1+accepted(paths, rest))
        steps.append(step)
        position += step
    if schedule(steps) != adaptive.depths:
        raise ValueError("Depth depends on information outside previous checks")
    results["adaptive"] = steps
    validate(results, len(answer))
    return results


def validate(data, length):
    expected = {f"d{d}-w{w}": d for d in DEPTHS for w in WIDTHS}
    if not 2 <= length <= 2048 or set(data) != set(expected) | {"adaptive"}:
        raise ValueError("Missing path or invalid length")
    for key, path in data.items():
        if (any(type(step) is not int or not 1 <= step <= expected.get(key, 23)+1 for step in path)
                or sum(path) != length-1):
            raise ValueError("Invalid path through the reference")
    schedule(data["adaptive"])


@torch.inference_mode()
def run(args):
    if torch.get_num_threads() != 16:
        raise ValueError("Use 16 CPU threads")
    source(args.root)
    torch.manual_seed(42)
    location = snapshot(args.root)
    if args.part == "math":
        prompts, answers = math_inputs(args.records)
        cases = [(str(k), prompt, answers[k]) for k, prompt in enumerate(prompts)]
    elif args.part == "first":
        cases = list(references(args.root, location, 128))
    else:
        cases = list(transfer_rows(args.records, location))
    n, receipt = INPUTS[args.part]
    if len(cases) != n or len({c[0] for c in cases}) != n:
        raise ValueError("Unexpected case count")
    path = args.out/"paths.jsonl"
    args.out.mkdir(parents=True, exist_ok=False)
    net = target_model(location, device="cpu", disable_mmap=True)
    weights, rev = load_rival(args.root, "dspine", net, "cpu")
    if rev != catalog()["models"]["dspine"]["revision"]:
        raise ValueError("Changed DSpine weights")
    cap = max(1536, max(len(p)+len(y) for _, p, y in cases)+32)
    drafts = {d: GraphTree(weights, "dspine", name, net, cap) for d, name in DEPTHS.items()}
    adaptive = AdaptiveDepth(weights, net, cap, capture=False)
    with path.open("x") as stream:
        for i, (_, prompt, answer) in enumerate(cases):
            x = torch.tensor([prompt+answer[:-1]])
            y = net.model(input_ids=x, output_hidden_states=True, use_cache=False)
            hidden = {j+1: y.hidden_states[j+1] for j in weights[0].target_layer_ids}
            del y
            data = replay(drafts, adaptive, prompt, answer, hidden)
            append(stream, dict(index=i, prompt=digest(prompt), answer=digest(answer),
                                length=len(answer), paths=data))
            print("ROUTE", i, {k: len(v) for k, v in data.items()}, flush=True)
    checksum = sha_file(path)
    rows = checked_lines(path, checksum)
    if len(rows) != n:
        raise ValueError("Incomplete replay")
    for i, r in enumerate(rows):
        if r["index"] != i or r["prompt"] != digest(cases[i][1]) or r["answer"] != digest(cases[i][2]):
            raise ValueError("Unexpected order or changed answer")
        validate(r["paths"], len(cases[i][2]))
    write_json(args.out/"complete.json", dict(sha256=checksum, teacher=TARGET, drafter=rev,
               part=args.part, count=n, reference=receipt, capacity=cap, release=os.environ["REUSE_COMMIT"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "out", "records"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--part", choices=tuple(INPUTS), required=True)
    run(p.parse_args())
