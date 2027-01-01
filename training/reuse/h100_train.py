"""Train Compact or a matched control from scratch on one H100 at a time."""
from __future__ import annotations

import argparse
from contextlib import closing, contextmanager, nullcontext
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time

import numpy as np
import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from . import h100_corpus as data, h100_models as models, h100_state as st
from . import matched_compact, matched_deepspec, matched_eval
from .artifacts import device_info, digest, read, snapshot, target_model
from .compact import Compact
from .h100_storage import require_space
from .train import DATA_SHA

METHODS = {"compact": matched_compact.propose, "dspark": matched_deepspec.propose,
           "dflash": matched_deepspec.propose, "dspine": matched_eval.spine_propose}
VALIDATE = (0, 1, 8, 32, 128, 512, *st.SAVES)
TOTAL = dict(tokens=11_995_878_440, anchors=4_593_920_380)
STOP = None


def interrupt(sig, _frame):
    global STOP
    if STOP != signal.SIGTERM:
        STOP = sig


@contextmanager
def process_group():
    import torch.distributed as dist
    with tempfile.TemporaryDirectory() as work:
        dist.init_process_group("nccl", rank=0, world_size=1,
                                init_method=(Path(work) / "rendezvous").as_uri())
        try:
            yield
        finally:
            dist.destroy_process_group()


def signature(method, info, train, valid, folder):
    path = folder / "manifest.json"
    if (sha_file(path) != DATA_SHA or len(valid) != 2098
            or valid.sha256 != read(path)["files"]["validation-selection.jsonl"]):
        raise ValueError("Unexpected selection data")
    if not re.fullmatch(r"[a-f0-9]{40}", info["release"] or ""):
        raise ValueError("Supply a pinned code release")
    return dict(format=1, method=method, corpus=train.identity, validation=valid.sha256,
                seed=st.SEED, epochs=st.EPOCHS, batch=st.BATCH, steps=st.STEPS, cap=data.CAP,
                anchors=data.ANCHORS, width=data.WIDTH, warmup=st.WARMUP, peak=st.PEAK,
                optimizer="AdamW .9/.999 eps=1e-8 wd=0 norm=1 fp32", sampler="cpu-ranks",
                **{k: info[k] for k in ("release", "target", "gpu", "torch", "cuda",
                                       "transformers", "deepspec")})


def aligned_reference(path, spec, until):
    if spec["method"] == "compact":
        if path is not None:
            raise ValueError("Compact sets the reference")
        return None
    if not path:
        raise ValueError("Supply Compact's exposure record for a matched control")
    baseline = read(path)
    if baseline["signature"] != {**spec, "method": "compact"}:
        raise ValueError("Control and reference settings differ")
    p = baseline["progress"]
    st.validate_progress(p)
    if p["step"] < until or digest(p) != baseline["progress_sha256"]:
        raise ValueError("Missing Compact updates or invalid progress digest")
    if str(until) not in p["validations"] and until in VALIDATE:
        raise ValueError("Missing Compact validation at requested step")
    audit(p)
    return p


def reserve(folder, update, step):
    # Count two rotating restarts plus a complete replacement before the rename.
    occupied = sum((folder / name).stat().st_size for name in ("resume-a.pt", "resume-b.pt")
                   if (folder / name).is_file())
    need = max(update.restart_bytes, 3 * update.restart_bytes - occupied)
    need += sum(update.candidate_bytes for k in st.SAVES
                if k >= step and not (folder / f"fixed-{k:05d}.json").exists())
    return require_space(folder, need + st.MARGIN, 128)


def batch_rows(train, order, epoch, batch):
    for offset in range(batch * st.BATCH, (batch + 1) * st.BATCH):
        idx = int(order[offset])
        ids, mask = train.row(idx, "cpu")
        starts = data.sample(mask, data.row_seed(len(train), epoch, offset))
        yield ids, mask, starts, data.receipt(ids, mask, starts)


def apply_batch(method, model, teacher, update, rows, step):
    device = next(iter(update.weights.values())).device
    torch.manual_seed(st.SEED + step)
    model.train()
    work, total = [], 0.
    for ids, mask, starts, receipt in rows:
        if STOP == signal.SIGTERM:
            return None
        value = models.loss(method, model, teacher, ids.to(device), mask.to(device),
                            starts.to(device), (step - 1) / st.STEPS) / st.BATCH
        value.backward()
        update.collect()
        total = total + value.detach().float().reshape(())
        work.append(receipt)
    if not math.isfinite(total.item()):
        raise ArithmeticError("Nonfinite training objective")
    lr, norm = update.step(step)
    return work, dict(loss=total.item(), lr=lr, norm=norm)


def stress(model, teacher, method, update, train, emit):
    """Check a maximum-length row with resident Adam state, without an optimizer update."""
    for row in np.flatnonzero(train._index[:, 1] == data.CAP):
        ids, mask = train.row(row, "cpu")
        starts = data.sample(mask, st.SEED)
        if len(starts) == data.ANCHORS and int(mask.sum()) >= 3072:
            break
    else:
        raise ValueError("Memory test needs a full row and 512 anchors")
    device = next(iter(update.weights.values())).device
    model.train()
    for _ in range(2):
        value = models.loss(method, model, teacher, ids.to(device), mask.to(device),
                            starts.to(device), 0.)
        if not torch.isfinite(value).all():
            raise ArithmeticError("Nonfinite memory test loss")
        (value / 2).backward()
        update.collect()
    norm = torch.nn.utils.clip_grad_norm_(list(update.master.values()), 1., error_if_nonfinite=True)
    if norm.item() <= 0:
        raise ArithmeticError("Zero memory test gradient")
    update.opt.zero_grad(set_to_none=True)
    update.collected = 0
    emit(event="memory_test", norm=norm.item(), optimizer_steps=0, **data.receipt(ids, mask, starts))


# Independent NumPy replay of the pinned token stream in Slurm job 14871029.
CHECKS = {
    1: ((488636, 197084, 1370545), "9845bd047457f1614dde2b19ef4cd00d80b4cf256cc771722739107b2715f198"),
    8: ((4088194, 1578756, 10977577), "696af243d374d0ac6eebbd4c9eefbbddd33ef7dc003b210aede2aa314bc1f46f"),
    32: ((16471409, 6295251, 43772741), "0eb699808996b518fe9664f0462545faf2559a6962ed478ec71a2ccff4799870"),
    64: ((32904460, 12624714, 87785074), "83ee4148a68685808de1aaa2cfec508b3bcde83a4526ebe8b1aa1b7b13ab798e"),
}


def audit(p):
    seen = p["validations"]
    if any(str(step) not in seen for step in VALIDATE if step < p["step"]):
        raise ValueError("Missing earlier validation")
    for key, result in seen.items():
        if (int(key) not in VALIDATE or result.get("windows") != 128
                or any(not re.fullmatch(r"[0-9a-f]{64}", result.get(field, ""))
                       or result[field] != seen["0"][field]
                       for field in ("panel_sha256", "truth_sha256"))):
            raise ValueError("Incomplete or inconsistent validation history")
    if p["step"] in CHECKS:
        actual = tuple(p["counts"][k] for k in st.FIELDS), digest(p["batches"])
        if actual != CHECKS[p["step"]]:
            raise ValueError("Exposure differs from independent CPU replay")
    if p["step"] == st.STEPS and any(p["counts"][k] != v for k, v in TOTAL.items()):
        raise ValueError("Final token or anchor count differs from the scheduled exposure")


def publish_progress(folder, spec, p, info):
    if info["step"] != p["step"] or info["progress_sha256"] != digest(p):
        raise ValueError("Restart and validated exposure do not match")
    write_json(folder / "exposure.json", dict(signature=spec, progress=p,
                                              progress_sha256=info["progress_sha256"]))


def record(folder, spec, p, update, emit):
    start = time.monotonic()
    info = st.save(folder, spec, p, update)
    publish_progress(folder, spec, p, info)
    emit(event="restart", seconds=time.monotonic() - start, **info)


def run(args, spec, model, teacher, train, valid, reference, update, emit):
    folder = args.out
    hashes = reference["batches"] if reference else None
    if args.method == "compact" and (type(model) is not Compact or update.size != 68_254_720
                                     or len(update.weights) != 22):
        raise ValueError("Expected the original 68,254,720-parameter Compact")
    p = st.resume(folder, spec, update, hashes) if args.resume else st.initial()
    audit(p)
    first = step = p["step"]
    if first > args.until:
        raise ValueError("Requested stop precedes the saved step")
    space = reserve(folder, update, first)
    emit(event="start", step=step, until=args.until, parameters=update.size,
         resume=args.resume, quota=space, signature=spec, corpus=train.summary)
    if args.resume:
        # A hard stop can occur after latest.json and before exposure.json.
        # Rebuild the latter from the already verified restart before freezing.
        publish_progress(folder, spec, p, read(folder / "latest.json"))
    else:
        record(folder, spec, p, update, emit)
    perm, last_epoch = None, -1
    persisted = first
    while True:
        training_done = step == args.until
        stopping = STOP is not None
        key = str(step)
        # If a warning falls on a milestone, finish its validation on the next allocation.
        if step in VALIDATE and key not in p["validations"] and not stopping:
            if step == 1:
                if persisted != step:
                    record(folder, spec, p, update, emit)
                restored = st.resume(folder, spec, update, hashes)
                if restored != p:
                    raise ValueError("The H100 checkpoint failed its first reload")
                emit(event="reloaded", step=step)
                stress(model, teacher, args.method, update, train, emit)
            result = matched_eval.evaluate(model, teacher, valid, METHODS[args.method], 128)
            for field in ("panel_sha256", "truth_sha256"):
                if reference and result[field] != reference["validations"][key][field]:
                    raise ValueError("Control differs from Compact's selection panel or truth")
                if step and result[field] != p["validations"]["0"][field]:
                    raise ValueError("Selection examples or target continuations changed")
            p["validations"][key] = result
            emit(event="validation", step=step, **result)
            persisted = -1
        # Publish a milestone only after its optimizer and validation are durable.
        # On restart, reconstruct the candidate from these exact FP32 masters.
        if persisted != step and (stopping or STOP or training_done or step in VALIDATE or step % 16 == 0):
            record(folder, spec, p, update, emit)
            persisted = step
        if step in st.SAVES and key in p["validations"]:
            if persisted != step:
                raise RuntimeError("A frozen model requires a restart at its validated step")
            emit(event="candidate", step=step, **st.freeze(folder, spec, p, update))
        if training_done and (step not in VALIDATE or key in p["validations"]):
            if step == st.STEPS:
                write_json(folder / "trained.json", dict(signature=spec, progress=p,
                           candidate=read(folder / f"fixed-{step:05d}.json"),
                           restart=read(folder / "latest.json")))
            emit(event="complete" if step == st.STEPS else "paused", step=step)
            return False
        if STOP:
            emit(event="interrupted", step=step, signal=int(STOP))
            if STOP == signal.SIGUSR1 and step > first:
                return True
            raise SystemExit(75)
        epoch, batch = divmod(step, st.PER_EPOCH)
        if epoch != last_epoch:
            perm = data.order(len(train), epoch)
            last_epoch = epoch
        torch.cuda.synchronize()
        start = time.monotonic()
        result = apply_batch(args.method, model, teacher, update, batch_rows(train, perm, epoch, batch),
                             step + 1)
        if result is None:
            # A termination can leave a partial batch. The weights still represent
            # the preceding complete update. Replay the entire batch after restart.
            update.opt.zero_grad(set_to_none=True)
            update.collected = 0
            continue
        rows, metrics = result
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        batch_sha = st.advance(p, rows, hashes, elapsed)
        step = p["step"]
        audit(p)
        emit(event="update", step=step, epoch=epoch + 1, seconds=elapsed,
             training_seconds=p["training_seconds"], exposure=batch_sha,
             batch={k: sum(r[k] for r in rows) for k in st.FIELDS}, totals=p["counts"], **metrics)


def args_for(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "inputs", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--gpu", choices=("H100", "H100-PCIe"), required=True)
    parser.add_argument("--until", type=int, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--resume", action="store_true")
    group.add_argument("--fresh", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.until <= st.STEPS:
        parser.error("Supply an absolute stop from 1 to 23380")
    if (args.method == "compact") != (args.reference is None):
        parser.error("Provide Compact's exposure only for a matched control")
    return args


def claim(folder, resume):
    if resume:
        if not (folder / "latest.json").is_file():
            raise FileNotFoundError("Missing requested restart. No fresh run was created.")
    else:
        folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    return (folder / "lease").open("a")


def main():
    args = args_for()
    signal.signal(signal.SIGUSR1, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    boot = time.monotonic()
    info = device_info(args.gpu)
    require_space(args.out, st.MARGIN, 128)
    if args.resume and not (args.out / "latest.json").is_file():
        raise FileNotFoundError("Missing requested restart")
    if not args.resume and args.out.exists():
        raise FileExistsError("Fresh training requires a new output path")
    folder = args.root / "data/local-round1"
    train = data.Corpus(args.inputs)
    weights = snapshot(args.root)
    scope = process_group() if args.method in ("dspark", "dflash") else nullcontext()
    with (closing(RegeneratedRows(folder / "validation-selection.jsonl",
                                  split="validation_selection", revision=TARGET)) as valid, scope):
        spec = signature(args.method, info, train, valid, folder)
        reference = aligned_reference(args.reference, spec, args.until)
        teacher = target_model(weights)
        torch.manual_seed(st.SEED)
        model = models.build(args.method, teacher, args.root, weights)
        update = st.Update(model)
        if not args.resume:
            reserve(args.out, update, 0)
        with claim(args.out, args.resume) as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)

            def emit(**event):
                line = json.dumps(dict(job=info["slurm"], elapsed=time.monotonic() - boot,
                                       peak_bytes=torch.cuda.max_memory_allocated(), **event),
                                  allow_nan=False)
                print(line, flush=True)
                with (args.out / "events.jsonl").open("a") as f:
                    print(line, file=f)

            emit(event="device", **info)
            again = run(args, spec, model, teacher, train, valid, reference, update, emit)
    if again:
        if STOP != signal.SIGUSR1:
            raise SystemExit(75)
        # Continue only this allocation's work after a successful, durable save.
        subprocess.run(["scontrol", "requeue", os.environ["SLURM_JOB_ID"]], check=True)


if __name__ == "__main__":
    main()
