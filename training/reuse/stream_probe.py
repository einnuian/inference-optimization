"""Test replacing completed requests on the eight development questions on CPU."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from .artifacts import digest, read, snapshot, source, target_model
from .graphdraft import GraphDraft
from .paired_decode import POLICIES
from .paired_probe import PAIR_CAP, ordinary
from .paired_qwen import PairedQwen
from .peers import catalog
from .pilot import append
from .rivals import load_rival
from .stream_decode import check, generate
from .transfer_probe import MATH_INPUTS, MATH_RECORDS, math_inputs


def evidence(results, starts, calls, cap, eos, policy, refill):
    """Keep the host decisions needed to recompute the admission schedule."""
    summary = check(results, starts, calls, cap, eos, policy, refill)
    return dict(starts=[list(s) for s in starts], summary=summary,
                steps=[[list(s[:4]) for s in p] for _, p in results])


def verify(ids, detail, cap, eos, policy, refill):
    if (not ids or any(type(x) is not int or x < 0 for row in ids for x in row)
            or any(len(s) != 4 or any(type(x) is not int for x in s)
                   for steps in detail["steps"] for s in steps)
            or any(len(s) != 2 or any(type(x) is not int for x in s) for s in detail["starts"])):
        raise ValueError("Expected integer tokens, paths and slot assignments")
    pairs = list(zip(ids, detail["steps"], strict=True))
    if detail != evidence(pairs, detail["starts"], detail["summary"]["calls"],
                          cap, eos, policy, refill):
        raise ValueError("Call counts do not match saved paths")
    return detail["summary"]


@torch.inference_mode()
def run(args):
    if torch.get_num_threads() != 16:
        raise ValueError("Use the original sixteen CPU threads")
    args.out.mkdir(parents=True, exist_ok=False)
    source(args.root)
    torch.manual_seed(42)
    path = snapshot(args.root)
    eos = set(read(path/"generation_config.json")["eos_token_id"])
    prompts, _ = math_inputs(args.math)
    inputs = [torch.tensor([p]) for p in prompts]
    target = target_model(path, device="cpu", disable_mmap=True)
    weights, revision = load_rival(args.root, "dspine", target, "cpu")
    if revision != catalog()["models"]["dspine"]["revision"]:
        raise ValueError("Unexpected released drafter")
    engine = PairedQwen(target, fixed=False)
    cap = PAIR_CAP
    version = dict(release=os.environ["REUSE_COMMIT"], teacher=TARGET, dspine=revision,
                   prompts=digest(prompts), panel=MATH_INPUTS, answers=MATH_RECORDS,
                   cap=cap, eos=sorted(eos), torch=str(torch.__version__), threads=torch.get_num_threads())
    write_json(args.out/"inputs.json", version)
    baseline = [ordinary(target, p, cap, eos) for p in inputs]
    print("ORDINARY", [len(x) for x in baseline], flush=True)
    data = args.out/"records.jsonl"
    with data.open("x") as stream:
        append(stream, dict(policy="transformers", ids=baseline))
        for policy, name in POLICIES.items():
            drafts = [GraphDraft(weights, "dspine", name, target)
                      if name is not None else None for _ in range(2)]
            for refill in (False, True):
                order = []
                rows, starts, calls = generate(engine, inputs, drafts, policy, cap, eos,
                                                refill=refill, audit=True, finished=order.append)
                ids = [r[0] for r in rows]
                detail = evidence(rows, starts, calls, cap, eos, policy, refill)
                stats = verify(ids, detail, cap, eos, policy, refill)
                if sorted(order) != list(range(len(inputs))):
                    raise ValueError("Every request must finish once")
                append(stream, dict(policy=policy, refill=refill, ids=ids, details=detail,
                                    completion_order=order))
                print("STREAM", policy, refill, stats, order, flush=True)
    write_json(args.out/"complete.json", dict(inputs=sha_file(args.out/"inputs.json"),
               records=sha_file(data), methods=list(POLICIES)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "math", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(parser.parse_args())
