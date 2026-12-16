"""Qualify the task-specific interpreter with public controls on the scoring host."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

from ..candidate_retention import sha_file
from .code_sandbox import isolated
from .heldout_keys import mark, read_keys, selected

ORIGINAL = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"


def controls(request, key, reference, run):
    if (reference["task_id"] != request.id or request.bare() != reference["prompt"]
            or key["id"] != request.id or key["entryPoint"] != reference["entry_point"]
            or key["test"] != reference["test"]):
        raise ValueError("The official prompt or test differs from the scoring files")
    cases = {"correct": reference["canonical_solution"], "code_fail": "    raise AssertionError()\n",
             "code_runtime": "    raise NotImplementedError()\n"}
    for expected, response in cases.items():
        status = mark(request, response, True, {request.id: key}, run)
        if status != expected:
            raise RuntimeError(f"{request.id} expected {expected}, got {status}")
    return Counter(cases.keys())


def qualify(base, receipt, source, wasm):
    if sha_file(source) != ORIGINAL:
        raise ValueError("Unexpected HumanEval archive")
    with gzip.open(source) as f:
        rows = {r["task_id"]: r for r in map(json.loads, f)}
    if len(rows) != 164:
        raise ValueError("Incomplete official release")
    examples = selected(base, receipt)
    keys = read_keys(base/"references")
    counts = Counter()
    with isolated(wasm) as run:
        for k, r in examples.items():
            if r.task == "humaneval":
                counts.update(controls(r, keys[k], rows[k], run))
            if r.task == "gsm8k":
                boxed = r"\boxed{"+str(keys[k]["answer"])+"}"
                if mark(r, boxed, True, keys) != "correct":
                    raise ValueError(f"Invalid reference for {k}")
                counts["math"] += 1
    if counts != dict(correct=48, code_fail=48, code_runtime=48, math=96):
        raise ValueError("Incomplete interpreter qualification")
    return dict(counts)


def main():
    p = argparse.ArgumentParser()
    for arg in ("benchmarks", "receipt", "source", "wasm"):
        p.add_argument("--"+arg, type=Path, required=True)
    args = p.parse_args()
    print(qualify(args.benchmarks, args.receipt, args.source, args.wasm))


if __name__ == "__main__":
    main()
