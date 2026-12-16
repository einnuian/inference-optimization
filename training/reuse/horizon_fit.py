"""Continue a verified Compact parent with and without eight new learned positions."""
from __future__ import annotations

import argparse
from contextlib import closing
import fcntl
import math
import os
from pathlib import Path
import time

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .artifacts import GPUS, device_info, digest, read, snapshot, target_model
from .horizon_probe import original
from .horizon_steps import BATCH, CHUNK, COUNT, MAX_LR, SOURCES, WARMUP, minibatch, order, pair, schedule, update
from .horizons import SEED, resize, restore
from .selection import FEATURES, selection_panel, validate_rollout
from .train import DATA_SHA, atomic_save, check_data

STUDY = "compact-nested-15-v1"
SLOTS = (7, 15)


def signature(args, sha, indices, *, release=None):
    return dict(study=STUDY, source=args.parent, weights=sha, teacher=TARGET, data=DATA_SHA,
                validation=FEATURES, order=digest(indices), seed=SEED, anchors=SOURCES[args.parent],
                steps=1 if args.gpu == "cpu" else COUNT, warmup=WARMUP, peak_lr=MAX_LR,
                batch=BATCH, chunk=CHUNK, device=args.gpu, torch=str(torch.__version__),
                widths=list(SLOTS), release=os.environ["REUSE_COMMIT"] if release is None else release)


def check_curve(history, spec, rows, indices, *, complete):
    if (len(history) > spec["steps"] or complete and len(history) != spec["steps"]
            or spec["order"] != digest(indices) or spec["widths"] != list(SLOTS)):
        raise ValueError("Missing paired steps or altered training order")
    for i, record in enumerate(history, 1):
        _, expected = minibatch(rows, indices, i, spec["anchors"], SLOTS)
        if (record["step"] != i or record["lr"] != schedule(i) or record["exposure"] != expected
                or set(record["metrics"]) != {"7", "15"}):
            raise ValueError("Input tokens, anchors or learning rate changed")
        for n in SLOTS:
            m = record["metrics"][str(n)]
            weights = m["fractions"]
            if (m["supervised"] != expected[f"valid{n}"] or m["first"][1] != expected["anchors"]
                    or not all(math.isfinite(m[k]) for k in ("loss", "norm", "kl", "weight", "new_weight"))
                    or len(m["position_norms"]) != n
                    or any(v < 0 or not math.isfinite(v) for v in m["position_norms"])
                    or len(weights) != n or not all(0 <= v <= 1 for v in weights)
                    or abs(sum(weights)-1) > 1e-5 or abs(sum(weights[7:])-m["new_weight"]) > 1e-5):
                raise ValueError("Invalid supervision counts or loss weights")


def checkpoint(path, spec, records, models, opts):
    atomic_save(path, dict(signature=spec, records=records,
                           weights=[m.state_dict() for m in models],
                           optimizers=[opt.state_dict() for opt in opts]))


def resume(path, spec, rows, indices, models, opts):
    if not path.exists():
        return []
    ck = torch.load(path, map_location="cpu", weights_only=True)
    records = ck["records"]
    if ck["signature"] != spec or not records or len(records)%32:
        raise ValueError("Resume requires the original configuration and a complete update")
    check_curve(records, spec, rows, indices, complete=False)
    for m, state, opt, optimizer in zip(models, ck["weights"], opts, ck["optimizers"], strict=True):
        m.load_state_dict(state, strict=True)
        opt.load_state_dict(optimizer)
        if (not opt.state or any(int(v["step"]) != len(records) for v in opt.state.values()) or
                any(not torch.isfinite(p).all() for p in m.parameters())):
            raise ValueError("Divergent optimizer steps or nonfinite parameters")
    return records


def validate(models, teacher, panel):
    trials = {"seven": models[0], "fifteen": models[1], "cropped": resize(models[1], 7)}
    return {k: validate_rollout(m, teacher, panel, lambda: False) for k, m in trials.items()}


def fit(args, rows, valid):
    device = "cpu" if args.gpu == "cpu" else "cuda"
    runtime = (dict(cpu=torch.backends.cpu.get_cpu_capability(), threads=torch.get_num_threads(),
                    slurm=os.environ["SLURM_JOB_ID"]) if device == "cpu" else device_info(args.gpu))
    out = args.out
    if (out/"complete.json").exists():
        raise FileExistsError("The completed pair is immutable")
    torch.manual_seed(SEED)
    base, sha = original(args, args.parent)
    indices = order(rows)
    spec = signature(args, sha, indices)
    print("DESIGN", spec, flush=True)
    panel = selection_panel(args.features, valid, device)
    teacher = target_model(snapshot(args.root), device=device, disable_mmap=True)
    models, opts = pair(base, device)
    last = out/"last.pt"
    curve = resume(last, spec, rows, indices, models, opts)
    if not curve:
        initial = validate(models, teacher, panel)
        write_json(out/"initial.json", dict(signature=spec, results=initial))
    initial = read(out/"initial.json")
    if initial["signature"] != spec:
        raise ValueError("Different starting weights")
    print("START", len(curve), initial["results"], flush=True)
    for step in range(len(curve)+1, spec["steps"]+1):
        start = time.monotonic()
        examples, exposure = minibatch(rows, indices, step, spec["anchors"], SLOTS)
        result = update(models, opts, teacher, examples, exposure, step)
        if device == "cuda":
            torch.cuda.synchronize()
        result.update(job=runtime["slurm"], seconds=time.monotonic()-start,
                      peak=torch.cuda.max_memory_allocated() if device == "cuda" else None)
        curve.append(result)
        if step == 1 or step % 8 == 0:
            print("UPDATE", result, flush=True)
        if step % 32 == 0 and step != spec["steps"]:
            checkpoint(last, spec, curve, models, opts)
    check_curve(curve, spec, rows, indices, complete=True)
    final = validate(models, teacher, panel)
    print("FINAL", final, flush=True)
    files = {}
    for m in models:
        width = m.c.slots
        dest = out/f"width-{width}.pt"
        if any(not torch.isfinite(p).all() for p in m.parameters()):
            raise ValueError("Invalid trained model")
        payload = dict(signature=spec, width=width, model=m.state_dict(), history=digest(curve))
        atomic_save(dest, payload)
        saved = torch.load(dest, map_location="cpu", weights_only=True)
        recovered = restore(base, width, saved["model"])
        if (saved["signature"] != spec or saved["width"] != width or saved["history"] != digest(curve)
                or any(not torch.equal(v.cpu(), recovered.state_dict()[k]) for k, v in m.state_dict().items())):
            raise ValueError("The reloaded model differs from the final update")
        files[dest.name] = sha_file(dest)
    write_json(out/"complete.json", dict(signature=spec, runtime=runtime, checkpoints=files,
               records=curve, initial=initial["results"], final=final))
    last.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser()
    for k in ("root", "match", "features", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--parent", required=True, choices=tuple(SOURCES))
    p.add_argument("--gpu", required=True, choices=("cpu", *GPUS))
    p.add_argument("--dense", type=Path)
    args = p.parse_args()
    if args.parent in ("read-512", "adapter-512") and not args.dense:
        p.error("A dense parent requires its source directory")
    folder = args.root/"data/local-round1"
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/".lock").open("a") as lock, \
            closing(RegeneratedRows(folder/"train.jsonl", split="train", revision=TARGET)) as train, \
            closing(RegeneratedRows(folder/"validation-selection.jsonl",
                                    split="validation_selection", revision=TARGET)) as valid:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_data(folder, train, valid)
        fit(args, train, valid)


if __name__ == "__main__":
    main()
