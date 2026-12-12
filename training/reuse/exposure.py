"""Measure the effect of showing the drafter a specific seven-token window.

Compare the first sampled position to draw 65 in the same training turn.
Exclude both if either label window intersects another sampled window. The
two positions are exchangeable under the draw before training. Only one
contributes a direct loss. Both positions can appear as input context.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path
import os
import random

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from ..refresh_warmup import sample_cuts
from .artifacts import digest, read, snapshot, target_model
from .diagnostic import WIDTH, compact_models, compact_score, frame_for
from .pilot import append
from .supervision import selection
from .train import ANCHORS, BATCH, DATA_SHA, SEED, STEPS, check_data

BEFORE = 1536
NAMES = [f"prefix-{BEFORE}", f"prefix-{STEPS}"]


def twins(length, cursor, count=ANCHORS, width=WIDTH):
    """Select before inspecting a label, a teacher score or a model output."""
    if length <= count:
        return None
    samples = sample_cuts(length, count+1, SEED, cursor)
    a, b = samples[0], samples[-1]
    if (max(a, b)+width > length or abs(a-b) < width or
            any(min(abs(p-a), abs(p-b)) < width for p in samples[1:-1])):
        return None
    return a, b


def choose(rows, order, first=BEFORE*BATCH, n=None):
    if len(order) != len(set(order)) or not 0 < first < len(order):
        raise ValueError("Requires a single pass in a known order")
    seen = {rows[i]["group_id"] for i in order[:first]}
    eligible = []
    for cursor in range(first, len(order)):
        idx = order[cursor]
        row = rows[idx]
        if row["group_id"] in seen:
            continue
        seen.add(row["group_id"])
        cuts = twins(len(row["completion_ids"]), cursor)
        if cuts:
            eligible.append((cursor, idx, *cuts))
    # Use all eligible groups in the full study. Selection depends only on the
    # recorded sampling order, group membership and the lengths of the turns.
    if n is None and eligible:
        return eligible, len(eligible)
    if not eligible or len(eligible) < n:
        raise ValueError(f"Only {len(eligible)} eligible groups")
    return random.Random(20261212).sample(eligible, n), len(eligible)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--compact", required=True, type=Path, nargs=2)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    data = args.root/"data/local-round1"
    with closing(RegeneratedRows(data/"train.jsonl", split="train", revision=TARGET)) as rows, \
            closing(RegeneratedRows(data/"validation-selection.jsonl", split="validation_selection",
                                    revision=TARGET)) as valid:
        check_data(data, rows, valid)
        order = selection(rows, BATCH*STEPS)
        pairs, count = choose(rows, order)
        print("Eligible", count, "sample", len(pairs), flush=True)
        models, hashes = compact_models(args.compact)
        if list(models) != NAMES:
            raise ValueError("Expected the two prefix-training snapshots")
        for path in args.compact:
            signature = torch.load(path, weights_only=True, mmap=True, map_location="cpu")["signature"]
            if (signature["order"] != digest(order) or signature["batch"] != BATCH or
                    signature["anchors"] != ANCHORS or signature["seed"] != SEED or
                    "intervention" in signature):
                raise ValueError("Unrecognized exposure history")
        path = snapshot(args.root)
        target = target_model(path, device="cpu", disable_mmap=True)
        eos = set(read(path/"generation_config.json")["eos_token_id"])
        result = args.out/"pairs.jsonl"
        with result.open("x") as stream:
            for j, (cursor, index, a, b) in enumerate(pairs, 1):
                row = rows[index]
                out = dict(pair=j, group=digest(row["group_id"]), update=cursor//BATCH+1,
                           tokens=len(row["completion_ids"]))
                for name, start in [("trained", a), ("other", b)]:
                    frame, label, y, _, teacher = frame_for(target, row, index, eos, cut=start)
                    del y
                    scores = {k: compact_score(model, target, frame, teacher) for k, model in models.items()}
                    out[name] = dict(cut=start, length=label["length"], models=scores,
                                     confidence=label["first_prob"], agreement=label["agreement"])
                append(stream, out)
                if j == 1 or j % 16 == 0:
                    print("Scored", j, flush=True)
        write_json(args.out/"study.json", dict(teacher=TARGET, data=DATA_SHA, release=os.environ["REUSE_COMMIT"],
                   eligible=count, n=len(pairs), sample=digest(pairs), files=hashes, sha256=sha_file(result)))


if __name__ == "__main__":
    main()
