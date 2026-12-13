"""Isolate value choice and channel scaling with synchronized Compact students."""
from __future__ import annotations

import argparse
from contextlib import closing
import fcntl
import math
import os
from pathlib import Path
import platform
import signal
import time

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from . import train
from .artifacts import digest, snapshot, target_model
from .compact import Config
from .initialization import check_counts
from .revisit import ORIGINAL
from .score_context import panels
from .score_loss import objective, prepare
from .score_memory import ARMS, ScoreMemory
from .selection import FEATURES
from .shortlist_train import LIMIT, MILESTONES, fingerprint, fit
from .supervision import selection


def students(cfg=Config()):
    first = ScoreMemory(ARMS[0], cfg)
    models = {ARMS[0]: first}
    for name in ARMS[1:]:
        model = ScoreMemory(name, cfg)
        model.load_state_dict(first.state_dict())
        models[name] = model
    optim = {name: torch.optim.AdamW(m.parameters(), lr=train.learning_rate(1), betas=(.9, .95),
                                      weight_decay=.01, fused=False) for name, m in models.items()}
    return models, optim


def signature(order, models, contexts):
    hashes = {fingerprint(model) for model in models.values()}
    if (digest(order) != ORIGINAL or train.BATCH != 8 or train.SEED != 42 or train.ANCHORS != 64
            or train.STEPS != 2304 or len(hashes) != 1 or tuple(models) != ARMS):
        raise ValueError("Changed drawing order, initialization or optimizer schedule")
    return dict(train.recipe("prefix", "cpu", order), initial_sha256=hashes.pop(),
                selection=FEATURES, limit=LIMIT, arms=list(ARMS), threads=torch.get_num_threads(),
                contexts=sha_file(contexts/"contexts.json"))


def start():
    return dict(step=0, validated=-1, tokens=0, anchors=0, rows=0, sampling=digest([]), curve={})


def restore(path, models, optim, spec):
    if not path.is_file():
        return start()
    state = torch.load(path, weights_only=True, map_location="cpu")
    p = state["progress"]
    if (state["signature"] != spec or not 0 <= p["step"] <= LIMIT
            or set(state["models"]) != set(ARMS) or set(state["optimizers"]) != set(ARMS)
            or p["validated"] > p["step"] or p["validated"] not in (-1, *MILESTONES)
            or set(p["curve"]) != {str(i) for i in MILESTONES if i <= p["validated"]}
            or any(p[k] < 0 for k in ("tokens", "anchors", "rows"))):
        raise ValueError("Unexpected optimizer or sampling history")
    for k in ARMS:
        models[k].load_state_dict(state["models"][k])
        optim[k].load_state_dict(state["optimizers"][k])
    return p


def update(models, optim, teacher, rows, order, progress, stopped):
    """Interleave the students and update all three only after eight full replies."""
    step = progress["step"]
    stats = {k: dict(seconds=0., objective=0.) for k in ARMS}
    lr = train.learning_rate(step+1)
    trace, teacher_seconds = progress["sampling"], 0.
    tokens = anchors = labels = 0
    for k in ARMS:
        models[k].train()
        optim[k].zero_grad(set_to_none=True)
        optim[k].param_groups[0]["lr"] = lr
    for i in range(step*train.BATCH, (step+1)*train.BATCH):
        if stopped():
            return None
        row = rows[order[i]]
        t = time.perf_counter()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            reply = prepare(teacher, row, i, models["original"].c)
        teacher_seconds += time.perf_counter()-t
        tokens += reply.tokens
        anchors += len(reply.cuts)
        labels += int(reply.full.valid.sum())
        trace = digest([trace, i, order[i], reply.cuts])
        offset = i % len(ARMS)
        for k in ARMS[offset:]+ARMS[:offset]:
            if stopped():
                return None
            t = time.perf_counter()
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss, _ = objective(models[k], teacher.get_output_embeddings(), reply)
            (loss/train.BATCH).backward()
            stats[k]["objective"] += float(loss.detach())/train.BATCH
            stats[k]["seconds"] += time.perf_counter()-t
            del loss
        del reply
    if stopped():
        return None
    for k in ARMS:
        if not math.isfinite(stats[k]["objective"]):
            raise FloatingPointError("Nonfinite objective")
        stats[k]["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(
            models[k].parameters(), 1., error_if_nonfinite=True))
    for k in ARMS:
        t = time.perf_counter()
        optim[k].step()
        stats[k]["optimizer_seconds"] = time.perf_counter()-t
    progress.update(step=step+1, sampling=trace)
    counts = dict(tokens=tokens, anchors=anchors, rows=labels)
    for k, n in counts.items():
        progress[k] += n
    return dict(step=step+1, lr=lr, sampling=trace, counts=counts, teacher_seconds=teacher_seconds,
                metrics=stats)


def check(p):
    check_counts(64, p)
    if (set(p["curve"]) != {str(i) for i in MILESTONES}
            or any(set(m) != set(ARMS) for m in p["curve"].values())
            or any(s["windows"] != 128 or s["possible"] != 887 or not 0 <= s["matched"] <= 887
                   for m in p["curve"].values() for s in m.values())
            or len({digest(s) for s in p["curve"]["0"].values()}) != 1):
        raise ValueError("Incomplete validation or different initial predictions")


def publish(folder, models, spec, p):
    check(p)
    outputs = {}
    for name, model in models.items():
        file = folder/f"{name}.pt"
        train.atomic_save(file, dict(signature=spec, model=model.state_dict(), arm=name,
                                    step=LIMIT, sampling=p["sampling"]))
        outputs[file.name] = sha_file(file)
    write_json(folder/"trained.json", dict(signature=spec, progress=p, checkpoints=outputs))
    (folder/"last.pt").unlink(missing_ok=True)


def run(args, rows, validation):
    reference = panels(args.contexts, args.features, validation, selection_only=True)
    teacher = target_model(snapshot(args.root), device="cpu", disable_mmap=True)
    torch.manual_seed(train.SEED)
    order = selection(rows, train.BATCH*train.STEPS)
    models, optim = students()
    spec = signature(order, models, args.contexts)
    identity = dict(slurm=os.environ["SLURM_JOB_ID"], host=platform.node(), device="cpu",
                    threads=torch.get_num_threads(), torch=str(torch.__version__),
                    release=os.environ["REUSE_COMMIT"], target=TARGET)
    print("RUNTIME", identity, flush=True)
    fit(args.out, teacher, rows, reference["selection"], identity, order, spec, models, optim,
        resume=restore, advance=update, finish=publish)


def main():
    parser = argparse.ArgumentParser()
    for field in ("root", "features", "contexts", "out"):
        parser.add_argument("--"+field, type=Path, required=True)
    args = parser.parse_args()
    if torch.get_num_threads() != 16:
        raise ValueError("Use the 16-thread CPU pilot")
    args.out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGUSR1, train.request_stop)
    signal.signal(signal.SIGTERM, train.request_stop)
    data = args.root/"data/local-round1"
    with (args.out/"lease").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (args.out/"trained.json").exists():
            raise ValueError("The synchronized pilot already finished")
        with (closing(RegeneratedRows(data/"train.jsonl", split="train", revision=TARGET)) as rows,
              closing(RegeneratedRows(data/"validation-selection.jsonl",
                                      split="validation_selection", revision=TARGET)) as valid):
            train.check_data(data, rows, valid)
            run(args, rows, valid)


if __name__ == "__main__":
    main()
