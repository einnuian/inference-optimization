"""Complete the local H100 PCIe cohort using Compact's two-pass sequence of updates."""
import argparse
from contextlib import closing
from dataclasses import asdict
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

import torch

from ..candidate_retention import write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .artifacts import device_info, digest, read, snapshot, target_model
from .l40s_spine import DSpine
from .matched_round1 import COUNTS, STEPS, verify
from .spine_pilot import BATCH, CFG, ORDER, SEED, Update, backward
from .spine_pilot_eval import evaluate
from .train import atomic_save, check_data
from .update_inputs import batches, control, schedule

GPU = "H100-PCIe"
SAVE = (64, 256, 1152, 2304, 3456, STEPS)
COLUMNS = ("tokens", "anchors", "second", "labels")
STOP = None


def interrupt(signum, _frame):
    global STOP
    STOP = signum


def verify_plan(plan, train, order, audit):
    exposure, groups = control(plan, audit)
    lengths = []
    with train.path.open("rb") as source:
        for row in map(json.loads, source):
            n = len(row["completion_ids"])
            lengths.append((len(row["prompt_ids"]) + n, n))
    if digest(order) != ORDER or len(order) != STEPS * BATCH:
        raise ValueError("Wrong training sequence")
    records, cuts = schedule(lengths, order)
    if cuts != read(plan)["data"]["cuts"] or [list(v) for v in batches(records, 512)] != groups:
        raise ValueError("Prediction positions differ from Compact")
    return exposure, batches(records, BATCH)


def fresh():
    return dict(step=0, validated=-1, training_seconds=0., counts=[0]*4, stream=digest([]))


def measure(work, expected):
    counts = [sum(row[k] for row in work) for k in COLUMNS]
    if len(work) != BATCH or tuple(counts) != tuple(expected):
        raise ValueError("Batch exposure differs from the recorded Compact schedule")
    return counts


def checkpoint(path, model, update, signature, progress):
    # One FP32 master, two FP32 moments and the fixed vocabulary codes total 12.38 GiB.
    if shutil.disk_usage(path.parent).free < 14 * 1024**3:
        raise OSError("Insufficient space for the next resumable DSpine checkpoint")
    atomic_save(path, dict(signature=signature, progress=progress, optimizer=update.opt.state_dict(),
                           master={k: p.detach() for k, p in update.master.items()},
                           transfer_codes=model.transfer_codes))


@torch.no_grad()
def restore(path, model, update, signature):
    if not path.is_file():
        return fresh()
    state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    p = state["progress"]
    if (state["signature"] != signature or state["master"].keys() != update.master.keys()
            or not 0 <= p["step"] <= STEPS or not -1 <= p["validated"] <= p["step"]):
        raise ValueError("Different data, model, training step or source")
    for name, v in update.master.items():
        saved = state["master"][name]
        if saved.shape != v.shape or saved.dtype != torch.float32:
            raise ValueError(f"Changed master tensor {name}")
        v.copy_(saved)
        update.weights[name].copy_(v)
    model.transfer_codes.copy_(state["transfer_codes"])
    update.opt.load_state_dict(state["optimizer"])
    if p["step"]:
        ticks = [update.opt.state[v]["step"] for v in update.master.values()]
        if not (torch.stack(ticks) == p["step"]).all():
            raise ValueError("AdamW state differs from the stored step")
    return p


def run(train, valid, order, expected, teacher, model, signature, out, emit):
    latest = out / "resume.pt"
    update = Update(model)
    progress = restore(latest, model, update, signature)
    initial = progress["step"]
    if progress["counts"] != [sum(row[i] for row in expected[:initial]) for i in range(4)]:
        raise ValueError("Checkpoint has a different exposure history")
    emit(event="ready", initial=initial, parameters=sum(p.numel() for p in update.master.values()))
    saved = initial if latest.exists() else -1
    while True:
        step = progress["step"]
        if not STOP and step in (0, 8, 32, *SAVE) and progress["validated"] < step:
            result = evaluate(model, teacher, valid, count=128 if step in SAVE else 32)
            emit(event="validation", step=step, **result)
            if step in SAVE:
                atomic_save(out / f"fixed-{step:04d}.pt",
                            dict(signature=signature, step=step, metrics=result, model=model.state_dict()))
            progress["validated"] = step
            saved = -1
        if step == STEPS and progress["validated"] == STEPS:
            if (progress["counts"][0], progress["counts"][3]) != COUNTS:
                raise ValueError("Final exposure check failed")
            write_json(out / "trained.json", dict(signature=signature, progress=progress))
            emit(event="complete", **progress)
            return
        if saved != step and (STOP or step in SAVE or step and step % 256 == 0):
            checkpoint(latest, model, update, signature, progress)
            saved = step
            emit(event="checkpoint", step=step)
        if STOP:
            # A time warning may resubmit only after additional committed optimizer steps.
            if STOP == signal.SIGUSR1 and step > initial:
                subprocess.run(["scontrol", "requeue", os.environ["SLURM_JOB_ID"]], check=True)
            raise SystemExit(75)

        step += 1
        model.train()
        torch.manual_seed(SEED + step)
        torch.cuda.synchronize()
        start = time.monotonic()
        work, avg = [], 0.
        for cursor in range((step - 1)*BATCH, step*BATCH):
            value, receipt = backward(model, teacher, train[order[cursor]], cursor, step, BATCH,
                                       rule="matched")
            update.collect()
            avg = avg + value / BATCH
            work.append(receipt)
        counts = measure(work, expected[step-1])
        if not math.isfinite(avg.item()):
            raise ArithmeticError("Nonfinite training objective")
        lr, norm = update.step(step)
        torch.cuda.synchronize()
        duration = time.monotonic() - start
        progress.update(step=step, stream=digest([progress["stream"], work]),
                        counts=[x+y for x, y in zip(progress["counts"], counts)],
                        training_seconds=progress["training_seconds"]+duration)
        emit(event="update", step=step, seconds=duration, training_seconds=progress["training_seconds"],
             lr=lr, norm=norm, loss=avg.item(), stream=progress["stream"], **dict(zip(COLUMNS, counts)))


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "out", "plan"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGUSR1, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    args.out.mkdir(parents=True, exist_ok=True)
    boot = time.monotonic()
    info = device_info(GPU)
    data = args.root / "data/local-round1"
    with (open(args.out/"lease", "a") as lock,
          closing(RegeneratedRows(data/"train.jsonl", split="train", revision=TARGET)) as train,
          closing(RegeneratedRows(data/"validation-selection.jsonl",
                                  split="validation_selection", revision=TARGET)) as valid):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (args.out/"trained.json").exists():
            print("The run already reached its final checkpoint.")
            return
        check_data(data, train, valid)
        order, audit = verify(args.root, train, valid)
        exposure, expected = verify_plan(args.plan, train, order, audit)
        signature = dict(method="local-dspine-7", teacher=TARGET, model=asdict(CFG), batch=BATCH,
                         steps=STEPS, seed=SEED, sampler="matched", gpu=GPU, release=info["release"],
                         audit=audit, schedule=exposure, training=train.sha256, validation=valid.sha256)
        restart = int(os.environ.get("SLURM_RESTART_COUNT", 0))

        def emit(**values):
            log = dict(restart=restart, wall_seconds=time.monotonic()-boot,
                       peak_bytes=torch.cuda.max_memory_allocated(), **values)
            line = json.dumps(log, allow_nan=False)
            print(line, flush=True)
            with (args.out/"events.jsonl").open("a") as stream:
                print(line, file=stream)

        emit(event="verified", signature=signature, device=info)
        teacher = target_model(snapshot(args.root))
        torch.manual_seed(SEED)
        model = DSpine(teacher, "cuda", CFG, chunk=64, share_frozen=True)
        run(train, valid, order, expected, teacher, model, signature, args.out, emit)


if __name__ == "__main__":
    main()
