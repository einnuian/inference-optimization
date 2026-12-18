"""Experiment A. Train four local drafters sequentially on one A6000 allocation."""
from __future__ import annotations

import argparse
from contextlib import closing
import fcntl
import gc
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
from . import matched_compact, matched_deepspec, matched_eval
from .artifacts import device_info, digest, read, snapshot, target_model
from .l40s_spine import DSpine
from .matched_round1 import STEPS, verify
from .spine_pilot import BATCH, CFG, ORDER, SEED, Update, example
from .spine_round1 import SAVE
from .train import atomic_save, check_data

METHODS = ("dspine", "dspark", "dflash", "compact")
FIELDS = ("tokens", "anchors", "labels")
CHECKS = {
    64: ((795_972, 32_146, 222_962),
         "34c5f7f6e2caf95ce388723c2bdc37d9dd53604b1bbb9f9c1cc5a9acfb01b08d"),
    STEPS: ((57_695_503, 2_333_614, 16_205_102),
            "f06f5ae091cc2e09b612100ae3bda79c69c49cb7eaed3a657fb7e030dd0d83fa"),
}
STOP = None


def interrupt(sig, _frame):
    global STOP
    STOP = sig


def build(method, teacher, root, path):
    torch.manual_seed(SEED)
    if method == "dspine":
        model = DSpine(teacher, teacher.get_input_embeddings().weight.device, CFG,
                       chunk=64, share_frozen=True)
        return model, matched_eval.spine_propose
    adapter = matched_compact if method == "compact" else matched_deepspec
    return adapter.build(method, teacher, root, path), adapter.propose


def backward(method, model, teacher, row, cursor, step, divisor=BATCH):
    device = next(model.parameters()).device
    ids, mask, starts, receipt = example(row, cursor, device)
    if method == "dspine":
        loss = model(teacher, ids, mask, (step-1)/STEPS, starts=starts) / receipt["labels"]
    else:
        adapter = matched_compact if method == "compact" else matched_deepspec
        loss = adapter.loss(model, teacher, row, ids, mask, starts)
    (loss / divisor).backward()
    return loss.detach().float().reshape(()), receipt


def update_once(method, model, teacher, trainer, train, order, step):
    model.train()
    torch.manual_seed(SEED + step)
    work, total = [], 0.
    for cursor in range((step-1)*BATCH, step*BATCH):
        loss, row = backward(method, model, teacher, train[order[cursor]], cursor, step)
        trainer.collect()
        total = total + loss / BATCH
        work.append(row)
    if not math.isfinite(total.item()):
        raise ArithmeticError("Nonfinite objective")
    lr, norm = trainer.step(step)
    return work, dict(loss=total.item(), lr=lr, norm=norm)


def record(progress, work, reference):
    step = progress["step"] + 1
    key = digest(work)
    if len(work) != BATCH or (reference is not None and reference[step-1] != key):
        raise ValueError(f"Prediction positions or labels diverged at update {step}")
    progress["batches"].append(key)
    progress["counts"] = [prior + sum(w[k] for w in work)
                          for prior, k in zip(progress["counts"], FIELDS)]
    progress["step"] = step
    if step in CHECKS and (tuple(progress["counts"]), digest(progress["batches"])) != CHECKS[step]:
        raise ValueError(f"Exposure differs from the independent replay at update {step}")


def cpu_copy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().to(device="cpu", copy=True)
    if isinstance(x, dict):
        return {k: cpu_copy(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return type(x)(cpu_copy(v) for v in x)
    return x


def state(signature, progress, model, trainer):
    return dict(signature=signature, progress=progress, optimizer=trainer.opt.state_dict(),
                master={k: v.detach() for k, v in trainer.master.items()},
                codes=getattr(model, "transfer_codes", None))


@torch.no_grad()
def restore(saved, signature, model, trainer):
    if saved["signature"] != signature or saved["master"].keys() != trainer.master.keys():
        raise ValueError("Unexpected checkpoint identity")
    p = saved["progress"]
    if not 0 <= p["step"] <= STEPS or len(p["batches"]) != p["step"]:
        raise ValueError("Invalid optimizer step")
    for k, v in trainer.master.items():
        src = saved["master"][k]
        if src.dtype != torch.float32 or v.shape != src.shape:
            raise ValueError(k)
        v.copy_(src)
        trainer.weights[k].copy_(v)
    if hasattr(model, "transfer_codes"):
        model.transfer_codes.copy_(saved["codes"])
    trainer.opt.load_state_dict(saved["optimizer"])
    if p["step"]:
        steps = torch.stack([trainer.opt.state[v]["step"] for v in trainer.master.values()])
        if not (steps == p["step"]).all():
            raise ValueError("Wrong optimizer step after restore")
    return p


def verify_panel(result, out):
    name = out / f"panel-{result['windows']}.json"
    hashes = {k: result[k] for k in ("panel_sha256", "truth_sha256")}
    if name.exists():
        if read(name) != hashes:
            raise ValueError("Greedy Qwen continuations or evaluation prompts changed")
    else:
        write_json(name, hashes)


def probe(method, model, teacher, trainer, row):
    # Test the longest context after Adam's allocation, including accumulated gradients.
    for cursor in (0, 1):
        loss, work = backward(method, model, teacher, row, cursor, 2, divisor=2)
        trainer.collect()
        if not torch.isfinite(loss):
            raise ArithmeticError("Nonfinite stress test")
    norm = torch.nn.utils.clip_grad_norm_(list(trainer.master.values()), 1., error_if_nonfinite=True)
    trainer.opt.zero_grad(set_to_none=True)
    return dict(grad_norm=float(norm), tokens=work["tokens"], anchors=work["anchors"])


def start_progress():
    return dict(step=0, counts=[0, 0, 0], batches=[], training_seconds=0., history={})


def boundaries(method, root, path, teacher, train, valid, order, longest, ident,
               out, limit, saved, reference, emit):
    folder = out / method
    folder.mkdir(exist_ok=True)
    signature = dict(method=method, **ident)
    model, propose = build(method, teacher, root, path)
    if any(p.requires_grad for p in teacher.parameters()):
        raise ValueError("The teacher must stay frozen")
    trainer = Update(model)
    resume = folder / "resume.pt"
    if saved is None and resume.exists():
        saved = torch.load(resume, weights_only=True, mmap=True, map_location="cpu")
    progress = restore(saved, signature, model, trainer) if saved else start_progress()
    del saved
    initial = progress["step"]
    if reference is not None and progress["batches"] != reference[:initial]:
        raise ValueError("Checkpoint exposure differs from local DSpine")
    emit(method=method, event="ready", step=initial, limit=limit,
         parameters=sum(v.numel() for v in trainer.master.values()))
    while True:
        step = progress["step"]
        if step in (0, 8, 32, *SAVE) and str(step) not in progress["history"]:
            scores = []
            for n in ((32, 128) if step == 64 else (128,) if step > 64 else (32,)):
                result = matched_eval.evaluate(model, teacher, valid, propose, count=n)
                verify_panel(result, out)
                scores.append(result)
                emit(method=method, event="validation", step=step, **result)
            progress["history"][str(step)] = scores
            if step in SAVE:
                atomic_save(folder/f"fixed-{step:04d}.pt",
                            dict(signature=signature, step=step, model=model.state_dict(), metrics=scores))
                write_json(folder/f"progress-{step:04d}.json", progress)
        if step == STEPS:
            write_json(folder/"trained.json", dict(signature=signature, progress=progress))
            resume.unlink(missing_ok=True)
            return None, progress
        if step >= limit and not STOP:
            # Keep warmup optimizer states in host RAM until all four checks have run.
            return cpu_copy(state(signature, progress, model, trainer)), progress
        if step > initial and (STOP or (step > 64 and step % 512 == 0)):
            required = sum(t.numel() for t in trainer.master.values()) * 12 + 2 * 1024**3
            if shutil.disk_usage(folder).free >= required:
                atomic_save(resume, state(signature, progress, model, trainer))
                emit(event="resume_saved", method=method, step=step)
            elif STOP:
                raise OSError("Insufficient shared space for a safe restart checkpoint")
            else:
                emit(event="resume_deferred", method=method, step=step)
        if STOP:
            if STOP == signal.SIGUSR1 and step > initial:
                subprocess.run(["scontrol", "requeue", os.environ["SLURM_JOB_ID"]], check=True)
            raise SystemExit(75)
        torch.cuda.synchronize()
        start = time.monotonic()
        work, metrics = update_once(method, model, teacher, trainer, train, order, step+1)
        torch.cuda.synchronize()
        elapsed = time.monotonic()-start
        record(progress, work, reference)
        progress["training_seconds"] += elapsed
        emit(event="update", method=method, step=step+1, seconds=elapsed,
             training_seconds=progress["training_seconds"], batch_sha256=progress["batches"][-1],
             counts=progress["counts"], **metrics)
        if step == 0:
            emit(method=method, event="longest_context", **probe(method, model, teacher, trainer, train[longest]))


def train_all(root, out):
    start = time.monotonic()
    info = device_info("A6000")
    restart = int(os.environ.get("SLURM_RESTART_COUNT", 0))

    def emit(**values):
        line = json.dumps(dict(wall_seconds=time.monotonic()-start, restart=restart,
                               uuid=info["uuid"], peak_bytes=torch.cuda.max_memory_allocated(),
                               **values), allow_nan=False)
        print(line, flush=True)
        with (out / "events.jsonl").open("a") as stream:
            print(line, file=stream)

    data = root/"data/local-round1"
    with (closing(RegeneratedRows(data/"train.jsonl", split="train", revision=TARGET)) as train,
          closing(RegeneratedRows(data/"validation-selection.jsonl",
                                  split="validation_selection", revision=TARGET)) as valid):
        check_data(data, train, valid)
        order, audit = verify(root, train, valid)
        if digest(order) != ORDER or len(order) != BATCH * STEPS or train.short_completions:
            raise ValueError("Unexpected reply order or missing adjacent assistant token")
        with train.path.open("rb") as stream:
            longest = max(enumerate(map(json.loads, stream)),
                          key=lambda item: len(item[1]["assistant_loss_mask"]))[0]
        ident = dict(teacher=TARGET, gpu=info["gpu"], release=info["release"], seed=SEED,
                     batch=BATCH, steps=STEPS, sampler="assistant", anchors=64, width=7,
                     train=train.sha256, valid=valid.sha256, order=digest(order))
        emit(event="start", identity=ident, device=info, audit=audit)
        path = snapshot(root)
        teacher = target_model(path)
        warm = {}
        reference = None
        for limit in (64, STEPS):
            for method in METHODS:
                folder = out/method
                if (folder/"trained.json").exists():
                    done = read(folder/"trained.json")
                    if (done["signature"] != dict(method=method, **ident)
                            or done["progress"]["step"] != STEPS
                            or digest(done["progress"]["batches"]) != CHECKS[STEPS][1]):
                        raise ValueError(f"Invalid previous run for {method}")
                    if method == "dspine":
                        reference = done["progress"]["batches"]
                    continue
                if limit == 64 and (folder/"resume.pt").exists():
                    # A prior allocation may already have trained beyond warmup.
                    if method == "dspine" and (folder/"progress-0064.json").exists():
                        reference = read(folder/"progress-0064.json")["batches"]
                    continue
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                warm[method], progress = boundaries(
                    method, root, path, teacher, train, valid, order, longest, ident, out,
                    limit, warm.pop(method, None), None if method == "dspine" else reference, emit)
                if method == "dspine":
                    reference = progress["batches"]
            emit(event="stage_complete", step=limit)
        write_json(out/"complete.json", dict(identity=ident, methods=METHODS, steps=STEPS,
                                              exposure=digest(reference), last_device=info))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    signal.signal(signal.SIGUSR1, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out/"lease", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (args.out/"complete.json").exists():
            train_all(args.root, args.out)


if __name__ == "__main__":
    main()
