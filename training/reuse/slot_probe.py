"""Measure the work and verify the output of four concurrent Qwen requests on CPU."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from .artifacts import digest, read, snapshot, source, target_model
from .graphdraft import GraphDraft
from .slot_decode import POLICIES, evidence, generate, verify
from .paired_probe import PAIR_CAP, ordinary
from .paired_qwen import PairedQwen
from .peers import catalog
from .pilot import append
from .rivals import load_rival
from .slot_parity import probe
from .transfer_probe import MATH_INPUTS, MATH_RECORDS, math_inputs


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
    engine = PairedQwen(target, fixed=False, owners=4)
    cap = PAIR_CAP
    version = dict(release=os.environ["REUSE_COMMIT"], teacher=TARGET, dspine=revision,
                   prompts=digest(prompts), panel=MATH_INPUTS, answers=MATH_RECORDS,
                   cap=cap, eos=sorted(eos), torch=str(torch.__version__), threads=torch.get_num_threads())
    tests = probe(engine, inputs[:4])
    write_json(args.out/"checks.json", tests)
    print("DECISIONS", sum(r["identical_decisions"] for r in tests), "of",
          sum(r["width"] for r in tests), flush=True)
    write_json(args.out/"inputs.json", version)
    baseline = [ordinary(target, p, cap, eos) for p in inputs]
    print("ORDINARY", [len(x) for x in baseline], flush=True)
    data = args.out/"records.jsonl"
    with data.open("x") as stream:
        append(stream, dict(policy="transformers", ids=baseline))
        active = None
        for name, policy in POLICIES.items():
            if active != policy.draft or policy.draft is None:
                active = policy.draft
                drafts = [GraphDraft(weights, "dspine", active, target)
                          if active is not None else None for _ in range(4)]
            order = []
            results, starts, calls = generate(engine, inputs, drafts, name, cap, eos,
                                               audit=True, finished=order.append)
            ids = [r[0] for r in results]
            detail = evidence(results, starts, calls, name, cap, eos)
            stats = verify(ids, detail, name, cap, eos)
            if sorted(order) != list(range(len(inputs))):
                raise ValueError("Every request must finish once")
            append(stream, dict(policy=name, ids=ids, details=detail, completion_order=order))
            print("SLOTS", name, stats, order, flush=True)
    write_json(args.out/"complete.json", dict(inputs=sha_file(args.out/"inputs.json"),
               checks=sha_file(args.out/"checks.json"), records=sha_file(data), methods=list(POLICIES)))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "math", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(parser.parse_args())
