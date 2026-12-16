"""Reconstruct Compact's paired update schedule from the original two-pass run."""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..refresh_warmup import sample_cuts
from ..regenerated_rows import RegeneratedRows
from .artifacts import digest, read
from .compact import Config
from .matched_round1 import (COUNTS, EPOCH_ENDS, REFERENCE_BATCH, REFERENCE_STEPS,
                             STEPS, TURNS, verify)
from .train import ANCHORS, BATCH, DATA_SHA, SEED, check_data, learning_rate
from .verified_arms import FIXED

BASE = "197f8c864a4aa7274ff3f1162ebf1b3e77e3091f"
PREPARATION = "2b42a7acb501e8eaca7d81a518340d924deaff6f"
EXPOSURE = "59588f3abc2f7852f0bf5f5310aa95c98a5eceac0e5191eeff4ad744be31acb8"
ORDER = "4fb6b47cf9cf239441d9f8239e93ba3e0e59efe55881dfdb2aab00561e725d73"


def control(path, audit):
    receipt = read(path)
    data = receipt["data"]
    groups = data["groups"]
    if (receipt["release"] != PREPARATION or digest(data) != EXPOSURE
            or data["audit"] != audit or len(groups) != REFERENCE_STEPS or
            list(map(sum, zip(*groups, strict=True))) != data["tokens"]):
        raise ValueError("Wrong schedule, gradient accumulation or reference training run")
    return EXPOSURE, groups


def supported(length, cuts, slots=7):
    if len(set(cuts)) != len(cuts) or not cuts or not 0 <= min(cuts) <= max(cuts) < length:
        raise ValueError("Invalid prediction positions")
    return len(cuts), sum(i+1 < length for i in cuts), sum(min(slots, length-i) for i in cuts)


def verify_record(r, index, batch, counts):
    expected = learning_rate(index*(batch//BATCH), STEPS)
    train = r["train"]
    n, one, two, labels = counts
    if (r["step"] != index or r["turns"] != index*batch or r["tokens"] != n or r["lr"] != expected
            or (train["first"][1], train["second"][1], train["supervised"]) != (one, two, labels)
            or not 0 <= train["first"][0] <= one or not 0 <= train["second"][0] <= two
            or not all(math.isfinite(r[k]) and r[k] >= 0 for k in ("seconds", "norm"))
            or not all(math.isfinite(train[k]) for k in ("loss", "kl", "weight"))):
        raise ValueError(f"Incorrect exposure, rate or training metric at update {index}")


def schedule(lengths, indices):
    """Hash every draw in order. Sum valid labels before comparing the two groupings."""
    starts = hashlib.sha256()
    records = []
    for cursor, j in enumerate(indices):
        n, length = lengths[j]
        cuts = sample_cuts(length, ANCHORS, SEED, cursor)
        starts.update(json.dumps([j, cuts], separators=(",", ":")).encode()+b"\n")
        records.append((n, *supported(length, cuts)))
    return records, starts.hexdigest()


def batches(records, batch):
    if batch not in (BATCH, REFERENCE_BATCH) or len(records) % batch:
        raise ValueError("Incomplete or unregistered accumulation")
    return [tuple(map(sum, zip(*records[i:i+batch], strict=True))) for i in range(0, len(records), batch)]


def reference(folder, audit, cases):
    meta = read(folder/"trained.json")
    sig, progress = meta["signature"], meta["progress"]
    expected = dict(model=asdict(Config()), mode="prefix", teacher=TARGET, data=DATA_SHA, seed=SEED,
                    order=ORDER, batch=BATCH, anchors=ANCHORS, steps=STEPS, gpu="H100-PCIe", release=BASE,
                    limit=STEPS, matched_round1=audit)
    if (any(digest(sig[k]) != digest(v) for k, v in expected.items()) or progress["step"] != STEPS or
            progress["validated"] != STEPS or (progress["tokens"], progress["rows"]) != COUNTS or
            meta["epoch_files"] != {str(k): v for k, v in FIXED.items()}):
        raise ValueError("Unexpected reference protocol")
    for k, sha in FIXED.items():
        if sha_file(folder/f"fixed-{k:04d}.pt") != sha:
            raise ValueError("Changed reference checkpoint")
    curves, seen, validations = {}, [], []
    files = sorted(folder.glob("run-*.json"), key=lambda f: read(f)["initial_progress"]["step"])
    for f in files:
        run = read(f)
        log = folder/f.name.replace("run-", "curve-").replace(".json", ".jsonl")
        if run["signature"] != sig or run["initial_progress"]["step"] != len(seen):
            raise ValueError("Wrong resume point in the original two-pass run")
        for line in log.read_text().splitlines():
            row = json.loads(line)
            if "validation" in row:
                if len(seen) != row["step"]:
                    raise ValueError("Incorrect validation timing")
                validations.append(row["step"])
            else:
                seen.append(row)
        curves[log.name] = sha_file(log)
    if tuple(validations) != EPOCH_ENDS or len(seen) != STEPS:
        raise ValueError("Incomplete reference curve")
    for j, (row, counts) in enumerate(zip(seen, batches(cases, BATCH), strict=True), 1):
        verify_record(row, j, BATCH, counts)
    return dict(reference=sha_file(folder/"trained.json"), curves=curves)


def inputs(root, match):
    base = root/"data/local-round1"
    with (closing(RegeneratedRows(base/"train.jsonl", split="train", revision=TARGET)) as train,
          closing(RegeneratedRows(base/"validation-selection.jsonl", split="validation_selection",
                                  revision=TARGET)) as valid):
        check_data(base, train, valid)
        indices, audit = verify(root, train, valid)
        lengths = []
        with train.path.open("rb") as stream:
            for row in map(json.loads, stream):
                n = len(row["completion_ids"])
                lengths.append((len(row["prompt_ids"])+n, n))
    if digest(indices) != ORDER or len(indices) != TURNS:
        raise ValueError("Changed model exposure")
    cases, cuts = schedule(lengths, indices)
    totals = list(map(sum, zip(*cases, strict=True)))
    if (totals[0], totals[3]) != COUNTS:
        raise ValueError("Expected original input and supervised token counts")
    grouped = batches(cases, REFERENCE_BATCH)
    if len(grouped) != REFERENCE_STEPS:
        raise ValueError("Expected 72 updates")
    result = reference(match, audit, cases)
    return dict(**result, audit=audit, cuts=cuts, tokens=totals, groups=[list(x) for x in grouped])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("root", "match", "out"):
        parser.add_argument("--"+key, required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    data = inputs(args.root, args.match)
    write_json(args.out/"inputs.json", dict(data=data, job=os.environ["SLURM_JOB_ID"],
               release=os.environ["REUSE_COMMIT"]))
    print("MATCH", digest(data), data["cuts"], data["tokens"], flush=True)
