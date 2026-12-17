"""Prepare disjoint CPU-generated Qwen trajectories for future-work experiments."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import json
import os
from pathlib import Path
import time

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .artifacts import digest, panel, read, snapshot, target_model
from .compact import Config
from .decode import generate
from .diagnostic import groups
from .native_panel import validate_ids
from .pilot import append
from .ranking_probe import Capture
from .train import DATA_SHA, check_data
from .validation_sample import choose, sample

TRAIN, VALID, SHARDS, CAP = 512, 128, 8, 128
TAPS = (*Config().taps, 35)
VERSION = "committed-greedy-v1"


def select(rows, old, reserved, size, split):
    excluded = {rows[i]["conversation_id"] for i in old}
    blocked = list(old)
    blocked.extend(i for i in range(len(rows)) if rows[i]["conversation_id"] in excluded)
    chosen = choose(rows, blocked, reserved, count=size)
    if len({x["conversation"] for x in chosen}) != size:
        raise ValueError("Repeated conversation")
    return [dict(split=split, **item, ids=rows[item["index"]]["prompt_ids"]) for item in chosen]


def validate(plan):
    rows = plan["rows"]
    if (plan["protocol"] != VERSION or plan["target"] != TARGET or plan["data"] != DATA_SHA
            or plan["cap"] != CAP or plan["shards"] != SHARDS or plan["identity"] != digest(rows)
            or [x["split"] for x in rows] != ["train"]*TRAIN+["validation"]*VALID):
        raise ValueError("Changed trajectory protocol")
    for key in ("prompt", "group", "conversation"):
        if len({x[key] for x in rows}) != TRAIN+VALID:
            raise ValueError(f"Repeated {key}")
    for item in rows:
        if (item["prompt"] != digest(item["ids"]) or item["length"] != len(item["ids"])
                or not 1 <= item["length"] <= 1024):
            raise ValueError("Changed prompt or length")


def freeze(root, out):
    path = snapshot(root)
    audit, existing, _ = sample(root, path)
    if any(audit[k] for k in ("shared_turns", "shared_groups", "shared_conversations", "shared_prompt_ids")):
        raise ValueError("Train and validation overlap")
    warm, mixed = panel(path, 30, CAP, device="cpu")
    reserved = {digest(x[0].tolist()) for _, x in warm+mixed}
    folder = root/"data/local-round1"
    with closing(RegeneratedRows(folder/"train.jsonl", split="train", revision=TARGET)) as training, \
            closing(RegeneratedRows(folder/"validation-selection.jsonl",
                                    split="validation_selection", revision=TARGET)) as validation:
        check_data(folder, training, validation)
        previous = [i for _, i in groups(validation)] + [x["index"] for x in existing]
        train = select(training, [], reserved, TRAIN, "train")
        valid = select(validation, previous, reserved, VALID, "validation")
    rows = train+valid
    plan = dict(protocol=VERSION, target=TARGET, data=DATA_SHA, cap=CAP, shards=SHARDS,
                rows=rows, audit=audit, identity=digest(rows))
    validate(plan)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/"inputs.json", plan)
    for split in (train, valid):
        print(len(split), Counter(x["source"] for x in split), digest(split))
    print("INPUTS", plan["identity"], sha_file(out/"inputs.json"), flush=True)


def pack(hidden, prompt, answer):
    """Keep the last 32 prompt rows and every generated state through the last prediction."""
    base = min(len(prompt), Config().window)
    start = len(prompt)-base
    end = len(prompt)+len(answer)-1
    if not 1 <= base or not answer or any(hidden[i+1].shape[:2] != (1, end) for i in TAPS):
        raise ValueError("Incomplete Qwen capture")
    features = torch.stack([hidden[i+1][0, start:end] for i in TAPS])
    if features.dtype != torch.bfloat16 or not torch.isfinite(features).all():
        raise ValueError("Invalid Qwen states")
    return dict(answer=answer, base=base, features=features, taps=TAPS)


def offsets(shard):
    if not 0 <= shard < SHARDS:
        raise ValueError("Unknown shard")
    return range(shard, TRAIN+VALID, SHARDS)


@torch.inference_mode()
def capture(root, out, shard):
    plan = read(out/"inputs.json")
    validate(plan)
    directory = out/f"part-{shard:02}"
    directory.mkdir(parents=True, exist_ok=True)
    inputs = list(offsets(shard))
    path = snapshot(root)
    eos = set(read(path/"generation_config.json")["eos_token_id"])
    torch.manual_seed(42)
    net = target_model(path, device="cpu", disable_mmap=True)
    if net.config.num_hidden_layers != 36:
        raise ValueError("Changed target")
    release = os.environ["REUSE_COMMIT"]
    signature = dict(plan=plan["identity"], protocol=VERSION, cpu=torch.backends.cpu.get_cpu_capability(),
                     release=release, torch=str(torch.__version__), threads=torch.get_num_threads())
    log = directory/"capture.jsonl"
    done = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    for index, row in enumerate(done):
        j = inputs[index]
        if (row["i"] != j or row["signature"] != signature
                or row["sha"] != sha_file(directory/f"{j:04}.pt")):
            raise ValueError("Different data, environment or interrupted output")
    print("BEGIN PART", shard, len(done), signature, flush=True)
    with log.open("a") as stream:
        for j in inputs[len(done):]:
            record = plan["rows"][j]
            prompt = record["ids"]
            start = time.monotonic()
            recorder = Capture(net, {}, extra_layers=TAPS)
            answer, _ = generate(recorder, torch.tensor([prompt]), None, CAP, eos)
            validate_ids(answer, CAP, eos)
            states = recorder.finish(len(prompt)+len(answer)-1)
            payload = pack(states, prompt, answer)
            if payload["features"].size(-1) != Config().target:
                raise ValueError("Unexpected target width")
            dest = directory/f"{j:04}.pt"
            tmp = dest.with_suffix(".partial")
            torch.save(dict(prompt=record["prompt"], **payload), tmp)
            tmp.replace(dest)
            elapsed = time.monotonic()-start
            append(stream, dict(i=j, signature=signature, split=record["split"], prompt=record["prompt"],
                                answer=digest(answer), length=len(answer), capped=answer[-1] not in eos,
                                seconds=elapsed, sha=sha_file(dest)))
            print("CAPTURED", j, len(answer), round(elapsed, 2), flush=True)
    write_json(directory/"complete.json", dict(signature=signature, count=len(inputs), sha256=sha_file(log)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shard", type=int)
    args = p.parse_args()
    if args.shard is None:
        freeze(args.root, args.out)
    else:
        capture(args.root, args.out, args.shard)


if __name__ == "__main__":
    main()
