"""Time the same four development questions individually and in one group."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import GPUS, device_info, digest, source, target_model
from .math_panel import grade, verified
from .native_panel import finish, question_block
from .packet_checks import challenges, products
from .packet_decode import generate, measure
from .packet_records import paths, record, sequence, summarize, verify
from .packet_system import COMPACT, METHODS, SERIAL, USED, make_engine, prepare, register
from .pilot import append

MAX_HITS = {k: 7 if k.startswith(COMPACT+"/") else width-1 for k, (width, _) in METHODS.items()}


def warmup(engine, drafts, prompts, eos):
    reference = None
    checks = {}
    for name, layout in METHODS.items():
        batch, _ = generate(engine, prompts, drafts[name], layout, 64, eos, audit=True)
        for prompt, item in zip(prompts, batch, strict=True):
            (alone,), _ = generate(engine, [prompt], drafts[name][:1], layout, 64, eos, audit=True)
            if alone != item:
                raise ArithmeticError(f"Changed warmup path under concurrent execution for {name}")
        ids = [x for x, _ in batch]
        if reference is None:
            reference = ids
        if ids != reference:
            raise ArithmeticError(f"Different Qwen tokens during warmup for {name}")
        checks[name] = digest(batch)
    return checks


def readings(engine, data, prompts, drafts, dest, eos):
    with (dest/"timing.jsonl").open("x") as stream:
        for key in sequence(data["labels"], data["methods"]):
            rep, j, indices, name = key
            batch = [prompts[i] for i in indices]
            result = measure(engine, batch, drafts[name][:len(batch)], METHODS[name], data["cap"], eos)
            append(stream, record(data, key, result))
            if (j+1) % len(METHODS) == 0:
                print("MEASURED", rep, indices, flush=True)


def audit(engine, data, prompts, drafts, dest, eos):
    with (dest/"paths.jsonl").open("x") as stream:
        for name, layout in METHODS.items():
            for start in range(0, len(prompts), 4):
                batch, _ = generate(engine, prompts[start:start+4], drafts[name], layout, data["cap"], eos, audit=True)
                for i, (ids, events) in enumerate(batch, start):
                    append(stream, dict(method=name, index=i, ids=ids, events=events))


def score(args, data, dest):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(data["paths"]["target"], local_files_only=True,
                                              trust_remote_code=False)
    items = question_block(verified(args.root, tokenizer, args.study), data["count"])
    if data["inputs"] != [x.ids for x in items]:
        raise ValueError("Changed grading keys")
    def load(name):
        return [json.loads(s) for s in (dest/name).read_bytes().splitlines()]
    rows = load("timing.jsonl")
    truth, traces = verify(data, rows, SERIAL, MAX_HITS)
    paths(data, load("paths.jsonl"), truth, traces)
    grades = [grade(tokenizer, ids, data["eos"], item.gold, data["cap"])
              for item, ids in zip(items, truth, strict=True)]
    return dict(grades=grades, paths=sha_file(dest/"paths.jsonl"),
                results=summarize(data, rows, truth, grades))


@torch.inference_mode()
def run(args):
    source(args.root)
    info = device_info(args.gpu)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    data, compact = register(args)
    dest = args.out
    dest.mkdir(parents=True, exist_ok=False)
    write_json(dest/"requests.json", data)
    info.update(method="development-groups", requests=digest(data), begin_ns=time.monotonic_ns())
    write_json(dest/"device.json", info)
    def tensors(rows):
        return [torch.tensor([ids], device="cuda", dtype=torch.long) for ids in rows]
    eos, prompts = set(data["eos"]), tensors(data["inputs"])
    warm = tensors(data["warm"])
    # Give all owners distinct histories using only the two warmup prompts.
    warm += [torch.cat([a, b], 1) for a, b in (warm, warm[::-1])]
    net = target_model(data["paths"]["target"], disable_mmap=True)
    engine = make_engine(net)
    checks = dict(products=products(engine), groups=challenges(engine, warm, USED))
    print("CHECKED", len(checks["products"]), len(checks["groups"]), flush=True)
    drafts = prepare(args.root, data, engine, compact)
    checks.update(warm=warmup(engine, drafts, warm, eos))
    torch.cuda.synchronize()
    info.update(setup_peak=torch.cuda.max_memory_allocated())
    torch.cuda.reset_peak_memory_stats()
    readings(engine, data, prompts, drafts, dest, eos)
    info.update(timing_peak=torch.cuda.max_memory_allocated())
    audit(engine, data, prompts, drafts, dest, eos)
    checks.update(score(args, data, dest))
    finish(dest, info, checks)


if __name__ == "__main__":
    cmd = argparse.ArgumentParser()
    for k in ("root", "study", "match", "out"):
        cmd.add_argument("--"+k, type=Path, required=True)
    cmd.add_argument("--gpu", choices=GPUS, required=True)
    run(cmd.parse_args())
