"""Synchronized CPU pilot of added positions with a frozen conditional vocabulary."""
from __future__ import annotations

import argparse
from contextlib import closing
from copy import deepcopy
from dataclasses import asdict
import fcntl
import hashlib
import math
import os
from pathlib import Path
import platform
import signal
import time
import uuid

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from . import train
from .artifacts import digest, read, snapshot, target_model
from .compact import Compact
from .initialization import check_counts
from .pilot import append
from .revisit import ORIGINAL
from .selection import FEATURES, selection_panel, validate_rollout
from .shortlist_loss import MAXIMUM, PRIMARY, RULES, SLOTS, coverage, objective, read_reply
from .supervision import selection

LIMIT = 256
MILESTONES = (0, 32, 128, LIMIT)
COUNTS = ("tokens", "anchors", "rows", "auxiliary_anchors", "auxiliary_rows",
          "primary_positions", "combined_positions", "extra_teacher_positions",
          "candidate_total", "candidate_rows", "with_extra")


def fingerprint(model):
    h = hashlib.sha256()
    for name, weights in model.state_dict().items():
        h.update(name.encode()+b"\0")
        h.update(weights.contiguous().numpy())
    return h.hexdigest()


def initialize(initial):
    students = {rule: deepcopy(initial) for rule in RULES}
    optimizers = {
        rule: torch.optim.AdamW(model.parameters(), lr=train.learning_rate(1),
                                betas=(.9, .95), weight_decay=.01, fused=False)
        for rule, model in students.items()
    }
    return students, optimizers


def signature(teacher_order, initial):
    if (digest(teacher_order) != ORIGINAL or train.BATCH != 8 or train.SEED != 42
            or train.ANCHORS != PRIMARY or train.STEPS != 2304):
        raise ValueError("Expected the original shuffled order, seed and training schedule")
    return dict(train.recipe("prefix", "cpu", teacher_order), selection=FEATURES, limit=LIMIT,
                initial_sha256=fingerprint(initial), arms=list(RULES), maximum=MAXIMUM,
                candidates=2, complete_slots=SLOTS, threads=torch.get_num_threads())


def start():
    return dict(step=0, validated=-1, curve={}, sampling=digest([]), **dict.fromkeys(COUNTS, 0))


def restore(path, students, optimizers, spec):
    if not path.is_file():
        return start()
    state = torch.load(path, weights_only=True, map_location="cpu")
    p = state["progress"]
    if (state["signature"] != spec or not 0 <= p["step"] <= LIMIT
            or set(state["models"]) != set(RULES) or set(state["optimizers"]) != set(RULES)
            or {int(i) for i in p["curve"]} != {i for i in MILESTONES if i <= p["validated"]}
            or p["validated"] > p["step"] or any(p[k] < 0 for k in COUNTS)):
        raise ValueError("Unexpected synchronized training state")
    for rule in RULES:
        students[rule].load_state_dict(state["models"][rule])
        optimizers[rule].load_state_dict(state["optimizers"][rule])
    return p


def save(path, students, optimizers, spec, progress):
    train.atomic_save(path, dict(signature=spec, progress=progress,
                      models={k: v.state_dict() for k, v in students.items()},
                      optimizers={k: v.state_dict() for k, v in optimizers.items()}))


def count(reply, row, cursor, trace):
    p = reply.plan
    length = len(row["completion_ids"])
    ids = [] if reply.ids is None else reply.ids.tolist()
    labels = SLOTS * len(p.new)
    record = dict(tokens=length+len(row["prompt_ids"]), anchors=len(p.primary),
                  rows=int(reply.full.valid.sum()), auxiliary_anchors=len(p.new),
                  auxiliary_rows=labels, primary_positions=coverage(p.primary, length),
                  combined_positions=coverage(p.primary+p.new, length),
                  extra_teacher_positions=reply.distinct, candidate_total=len(ids),
                  candidate_rows=labels*len(ids), with_extra=int(bool(labels)))
    return record, digest([trace, cursor, asdict(p), ids])


def update(students, optimizers, target, data, order, progress, stopped):
    """Only advance all three optimizers after a complete batch."""
    step = progress["step"]
    lr = train.learning_rate(step+1)
    totals = dict.fromkeys(COUNTS, 0)
    trace = progress["sampling"]
    stats = {k: dict(seconds=0., primary=0., auxiliary=0., objective=0.) for k in RULES}
    teacher = 0.
    for k in RULES:
        students[k].train()
        optimizers[k].zero_grad(set_to_none=True)
        optimizers[k].param_groups[0]["lr"] = lr
    for cursor in range(step*train.BATCH, (step+1)*train.BATCH):
        if stopped():
            return None
        row = data[order[cursor]]
        t = time.perf_counter()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            reply = read_reply(target, row, cursor, students["original"].c)
        teacher += time.perf_counter()-t
        record, trace = count(reply, row, cursor, trace)
        for k, value in record.items():
            totals[k] += value
        shift = cursor % len(RULES)
        for k in RULES[shift:]+RULES[:shift]:
            if stopped():
                return None
            t = time.perf_counter()
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss, pred, aux = objective(students[k], target.get_output_embeddings(), reply, k)
            (loss/train.BATCH).backward()
            stats[k]["seconds"] += time.perf_counter()-t
            stats[k]["objective"] += float(loss.detach())/train.BATCH
            stats[k]["primary"] += float(pred[0])/train.BATCH
            stats[k]["auxiliary"] += float(aux)/train.BATCH
            del loss, pred, aux
        del reply
    if stopped():
        return None
    for k in RULES:
        if not all(math.isfinite(x) for x in stats[k].values()):
            raise FloatingPointError("Nonfinite training objective")
        norm = torch.nn.utils.clip_grad_norm_(students[k].parameters(), 1., error_if_nonfinite=True)
        stats[k]["grad_norm"] = float(norm)
    for k in RULES:
        optimizers[k].step()
    progress.update(step=step+1, sampling=trace)
    for k in COUNTS:
        progress[k] += totals[k]
    return dict(step=step+1, metrics=stats, lr=lr, teacher_seconds=teacher,
                sampling=trace, counts=totals)


def check_final(p):
    check_counts(PRIMARY, p)
    if (set(p["curve"]) != {str(i) for i in MILESTONES}
            or any(set(v) != set(RULES) for v in p["curve"].values())
            or any(m["windows"] != 128 or m["possible"] != 887
                   for v in p["curve"].values() for m in v.values())
            or len({digest(v) for v in p["curve"]["0"].values()}) != 1
            or p["auxiliary_rows"] != p["auxiliary_anchors"]*SLOTS
            or not 0 < p["primary_positions"] < p["combined_positions"] <= p["tokens"]
            or not 0 < p["with_extra"] <= LIMIT*train.BATCH
            or p["candidate_total"] < 2*p["with_extra"]
            or p["candidate_rows"] < 2*p["auxiliary_rows"]):
        raise ValueError("Inconsistent exposure or validation results")


def publish(folder, students, spec, p):
    check_final(p)
    hashes = {}
    for k in RULES:
        path = folder/f"{k}-{LIMIT:04d}.pt"
        train.atomic_save(path, dict(signature=spec, arm=k, sampling=p["sampling"],
                          model=students[k].state_dict(), step=LIMIT))
        hashes[path.name] = sha_file(path)
    write_json(folder/"trained.json", dict(signature=spec, progress=p, checkpoints=hashes))
    (folder/"last.pt").unlink(missing_ok=True)


def run(folder, teacher, data, panel, identity):
    torch.manual_seed(train.SEED)
    order = selection(data, train.BATCH*train.STEPS)
    initial = Compact()
    spec = signature(order, initial)
    students, optimizers = initialize(initial)
    del initial
    fit(folder, teacher, data, panel, identity, order, spec, students, optimizers,
        resume=restore, advance=update, finish=publish)


def fit(folder, teacher, data, panel, identity, order, spec, students, optimizers,
        *, resume, advance, finish):
    """Run aligned students on the same fixed milestones and batch boundaries."""
    if set(students) != set(optimizers) or list(students) != spec["arms"]:
        raise ValueError("Student set or training order changed")
    last = folder/"last.pt"
    p = resume(last, students, optimizers, spec)
    stem = f"{identity['slurm']}-{uuid.uuid4().hex[:8]}"
    write_json(folder/f"run-{stem}.json", dict(runtime=identity, signature=spec,
               initial_progress=p, trainable=sum(x.numel() for x in students["original"].parameters())))

    def stopped():
        return train.STOP

    with (folder/f"curve-{stem}.jsonl").open("x") as log:
        while True:
            step = p["step"]
            if not stopped() and step in MILESTONES and p["validated"] != step:
                metrics = {}
                for k in students:
                    m = validate_rollout(students[k], teacher, panel, stopped)
                    if m is None:
                        break
                    metrics[k] = m
                if len(metrics) == len(students):
                    p["validated"] = step
                    p["curve"][str(step)] = metrics
                    append(log, dict(step=step, validation=metrics))
                    print("VALID", step, metrics, flush=True)
            if stopped() or (step % 32 == 0 and step < LIMIT):
                save(last, students, optimizers, spec, p)
            if stopped():
                raise SystemExit(75)
            if step == LIMIT:
                finish(folder, students, spec, p)
                print("TRAINED", p, flush=True)
                return
            t = time.perf_counter()
            record = advance(students, optimizers, teacher, data, order, p, stopped)
            if record is None:
                continue
            record["seconds"] = time.perf_counter()-t
            append(log, record)
            if step < 2 or (step+1) % 32 == 0:
                print("UPDATE", record, flush=True)


def main():
    parser = argparse.ArgumentParser()
    for field in ("root", "features", "out"):
        parser.add_argument("--"+field, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGUSR1, train.request_stop)
    signal.signal(signal.SIGTERM, train.request_stop)
    identity = dict(slurm=os.environ["SLURM_JOB_ID"], host=platform.node(), device="cpu",
                    threads=torch.get_num_threads(), torch=str(torch.__version__),
                    release=os.environ["REUSE_COMMIT"], target=TARGET)
    print("RUNTIME", identity, flush=True)
    data = args.root/"data/local-round1"
    with (args.out/"lease").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (args.out/"trained.json").is_file():
            saved = read(args.out/"trained.json")
            check_final(saved["progress"])
            if (saved["signature"]["release"] != identity["release"]
                    or any(sha_file(args.out/k) != v for k, v in saved["checkpoints"].items())):
                raise ValueError("The completed study changed")
            return
        with closing(RegeneratedRows(data/"train.jsonl", split="train", revision=TARGET)) as rows, \
                closing(RegeneratedRows(data/"validation-selection.jsonl",
                                        split="validation_selection", revision=TARGET)) as valid:
            train.check_data(data, rows, valid)
            panel = selection_panel(args.features, valid, "cpu")
            teacher = target_model(snapshot(args.root), device="cpu", disable_mmap=True)
            run(args.out, teacher, rows, panel, identity)


if __name__ == "__main__":
    main()
