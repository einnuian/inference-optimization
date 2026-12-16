"""Verify Compact's 512-reply control before comparing fixed exposures."""
from __future__ import annotations

from dataclasses import asdict
import json
import math

from ..candidate_retention import sha_file
from ..native_export_contract import TARGET
from .artifacts import GPUS, digest, read
from .compact import Compact, Config
from .matched_round1 import (CONTROL_ENDS, CONTROL_GPUS, REFERENCE_BATCH,
                             REFERENCE_STEPS, check_counts)
from .selection import selection_score
from .train import ANCHORS, DATA_SHA, SEED
from .update_inputs import EXPOSURE, ORDER, verify_record

TRAINER = "ef61021fbf927d7d42a912fd4ffdc08bcb6e0716"
# The ordered update counts and the data audit come from the independent CPU reconstruction.
COUNTS_SHA = "4904c9f72329a6816f457d9658b17e698797a7fab649a19ea8fdb1a37334aeaa"
AUDIT_SHA = "6827171c6f3bce9d304e63183c01ecc61d129151fe792b7b484f910e4b2dffc6"
TORCH = "2.9.1+cu126"


def signature(gpu, audit):
    if gpu not in CONTROL_GPUS or digest(audit) != AUDIT_SHA:
        raise ValueError("Unexpected training hardware or two-pass audit")
    return dict(model=asdict(Config()), mode="prefix", teacher=TARGET, data=DATA_SHA,
                seed=SEED, order=ORDER, batch=REFERENCE_BATCH, anchors=ANCHORS,
                steps=REFERENCE_STEPS, limit=REFERENCE_STEPS, gpu=gpu, release=TRAINER,
                torch=TORCH, matched_round1=audit, update_by="end_turn_8",
                control="matched-accumulation-v1", batches=EXPOSURE)


def validation(row):
    metrics = row["validation"]
    if (any(not math.isfinite(metrics[k]) for k in ("loss", "kl", "weight"))
            or any(not 0 <= metrics[k][0] <= metrics[k][1] == 128 for k in ("first", "second"))
            or metrics["supervised"] != 889):
        raise ValueError("Unexpected validation panel or loss")
    return dict(step=row["step"], metrics=metrics, score=selection_score(metrics))


def history(folder, receipt):
    """Reconstruct each resume point, including a pause exactly before validation."""
    spec = receipt["signature"]
    if digest(spec) != digest(signature(spec["gpu"], spec["matched_round1"])):
        raise ValueError("Unregistered Compact training recipe")
    check_counts(receipt["progress"], spec)
    files = {x.name[4:-5]: x for x in folder.glob("run-*.json")}
    curves = {x.name[6:-6]: x for x in folder.glob("curve-*.jsonl")}
    if not files or files.keys() != curves.keys():
        raise ValueError("Incomplete run records")
    runs = []
    for key, f in files.items():
        run = read(f)
        runtime = run["runtime"]
        job = str(runtime["slurm"])
        if (run["signature"] != spec or job != folder.name or not key.startswith(job+"-")
                or runtime["gpu"] != GPUS[spec["gpu"]] or runtime["target"] != TARGET
                or runtime["torch"] != TORCH or runtime["release"] != TRAINER):
            raise ValueError("Inconsistent training job, environment or signature")
        records = [json.loads(s) for s in curves[key].read_text().splitlines()]
        state = run["initial_progress"]
        runs.append(((state["step"], state["validated"], len(records)), state, records))

    counts, fixed = [], {}
    state = dict(step=0, best=None, rows=0, tokens=0, validated=-1)
    for _, initial, records in sorted(runs, key=lambda item: item[0]):
        if digest(initial) != digest(state):
            raise ValueError("Incomplete or overlapping optimizer history at resume")
        for row in records:
            step = state["step"]
            if "validation" in row:
                if row["step"] != step or step not in CONTROL_ENDS or step in fixed:
                    raise ValueError("Unexpected validation time")
                fixed[step] = current = validation(row)
                state["validated"] = step
                if state["best"] is None or current["score"] > state["best"]["score"]:
                    state["best"] = current
                continue
            if step in CONTROL_ENDS and step not in fixed:
                raise ValueError("Missing validation at a fixed exposure")
            train = row["train"]
            group = [row["tokens"], train["first"][1], train["second"][1], train["supervised"]]
            verify_record(row, step+1, REFERENCE_BATCH, group)
            state.update(step=step+1, rows=state["rows"]+group[3], tokens=state["tokens"]+group[0])
            counts.append(group)

    if (digest(counts) != COUNTS_SHA or tuple(fixed) != CONTROL_ENDS
            or digest(state) != digest(receipt["progress"])
            or set(receipt["epoch_files"]) != set(map(str, CONTROL_ENDS))
            or len(set(receipt["epoch_files"].values())) != len(CONTROL_ENDS)):
        raise ValueError("Different replies, labels, validation scores or fixed weights")
    return fixed


def read_control(path, payload, receipt):
    """Allow only the two fixed checkpoints even when the earlier one wins selection."""
    if set(payload) != {"signature", "model", "best"}:
        raise ValueError("Expected fixed weights with a validation record")
    step = payload["best"]["step"]
    if step not in CONTROL_ENDS or path.name != f"fixed-{step:04d}.pt":
        raise ValueError("Use the fixed 36- or 72-update weights")
    recorded = read(path.parent/"trained.json")
    if ((receipt is not None and digest(receipt) != digest(recorded))
            or digest(payload["signature"]) != digest(recorded["signature"])):
        raise ValueError("Checkpoint and training receipt disagree")
    fixed = history(path.parent, recorded)
    sha = sha_file(path)
    if (digest(payload["best"]) != digest(fixed[step])
            or sha != recorded["epoch_files"][str(step)]):
        raise ValueError("Fixed weights or scores disagree with the run")
    model = Compact()
    model.load_state_dict(payload["model"], strict=True)
    return f"prefix-control512-{step}", model.bfloat16().eval().requires_grad_(False), sha
