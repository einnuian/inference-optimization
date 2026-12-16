"""Validate both paired training histories before benchmarking either checkpoint."""
from __future__ import annotations

from contextlib import closing
from types import SimpleNamespace

import torch

from ..candidate_retention import sha_file
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .artifacts import GPUS, digest, read
from .horizon_fit import SLOTS, check_curve, signature
from .horizon_probe import original
from .horizon_steps import SOURCES, order
from .horizons import resize, restore
from .train import check_data

TRAINING = "281296881609adb2515ef4184858f2fc4afda319"


def restore_pair(folder, parent, base, sha, rows, *, pilot):
    if type(pilot) is not bool or parent not in SOURCES:
        raise ValueError("Unknown parent or study")
    completed = folder/"complete.json"
    meta = read(completed)
    spec = meta["signature"]
    device = spec["device"]
    if (pilot and device != "cpu" or not pilot and device not in GPUS):
        raise ValueError("Keep one-update CPU probes separate from completed training")
    runtime = meta["runtime"]
    if (not runtime["slurm"] or not pilot and (runtime["gpu"] != GPUS[device]
            or runtime["target"] != TARGET or runtime["release"] != TRAINING or not runtime["uuid"])):
        raise ValueError("Unidentified hardware or inconsistent release")
    indices = order(rows)
    expected = signature(SimpleNamespace(parent=parent, gpu=device), sha, indices, release=TRAINING)
    if spec != expected or set(meta["checkpoints"]) != {f"width-{w}.pt" for w in SLOTS}:
        raise ValueError("Changed schedule, source or trained models")
    check_curve(meta["records"], spec, rows, indices, complete=True)
    if meta["records"][-1]["job"] != runtime["slurm"]:
        raise ValueError("Wrong completing job")
    models = dict(parent=base)
    for w, key in zip(SLOTS, ("seven", "fifteen"), strict=True):
        path = folder/f"width-{w}.pt"
        if sha_file(path) != meta["checkpoints"][path.name]:
            raise ValueError("Changed continuation weights")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (saved["signature"] != spec or saved["width"] != w or
                saved["history"] != digest(meta["records"])):
            raise ValueError("Model weights and recorded training history differ")
        models[key] = restore(base, w, saved["model"])
    models["cropped"] = resize(models["fifteen"], 7)
    receipt = dict(file=sha_file(completed), history=digest(meta["records"]), checkpoints=meta["checkpoints"],
                   source=parent, weights=sha, device=device, job=runtime["slurm"], steps=spec["steps"])
    return models, receipt


def load_pair(args, *, pilot=False):
    parent, sha = original(args, args.parent)
    folder = args.root/"data/local-round1"
    with closing(RegeneratedRows(folder/"train.jsonl", split="train", revision=TARGET)) as train, \
            closing(RegeneratedRows(folder/"validation-selection.jsonl",
                                    split="validation_selection", revision=TARGET)) as valid:
        check_data(folder, train, valid)
        models, receipt = restore_pair(args.pair, args.parent, parent, sha, train, pilot=pilot)
    return {k: v.bfloat16().eval().requires_grad_(False) for k, v in models.items()}, receipt
