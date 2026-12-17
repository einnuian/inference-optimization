"""Run the matched horizon comparison on the same physical card and registered prompts."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import GPUS, digest, panel, read, snapshot, source, target_model
from .grouped_qwen import CacheQwen
from .horizon_graph import ARMS, MODES, check, methods
from .horizon_load import load_pair
from .horizon_probe import window
from .horizon_steps import SOURCES
from .math_panel import CAP, grade, tokenize, verified
from .native_panel import begin, finish, make_record, question_block
from .order_check import test_attention
from .pilot import append, run_one
from .verified_arms import SERIAL
from .verified_panel import prompt_order, warmup

STUDY = "compact-horizon-v1"
NAMES = [SERIAL] + [a+"/"+m for a in ARMS for m in MODES]


def design(workload, warm, cases, path, eos, receipt, overlap):
    lengths = [len(p) for p in warm]+[len(p) for _, p in cases]
    sizes = {"gsm8k": 24, "mixed": 30}
    if (len(cases) != sizes[workload] or len(warm) != 2 or not min(lengths)
            or len({name for name, _ in cases}) != len(cases)
            or len({tuple(p) for p in warm+[p for _, p in cases]}) != len(lengths)
            or not eos or (overlap is None) != (workload == "mixed")):
        raise ValueError("Missing or overlapping questions")
    cap = max(2304, ((max(lengths)+CAP+32+63)//64)*64)
    if cap > 8192:
        raise ValueError("Long request beyond the registered limit")
    return dict(design=STUDY, workload=workload, count=len(cases), warm=warm, arms=NAMES,
                cap=CAP, capacity=cap, paths=dict(target=str(path)), eos=sorted(eos),
                labels=[name for name, _ in cases], inputs=[p for _, p in cases],
                training=receipt, overlap=overlap)


def panels(args, receipt):
    from transformers import AutoTokenizer
    from ..qualify_released import PROMPTS
    path = snapshot(args.root)
    eos = read(path/"generation_config.json")["eos_token_id"]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    items = question_block(verified(args.root, tok, args.study), 24)
    warm = [tokenize(tok, text) for text in PROMPTS]
    math = design("gsm8k", warm, [(str(x.index), x.ids) for x in items], path, eos, receipt,
                  sha_file(args.study/"panel.json"))
    prompts, cases = panel(path, 30, 128, device="cpu")
    mixed = design("mixed", [p[0].tolist() for _, p in prompts],
                   [(name, p[0].tolist()) for name, p in cases], path, eos, receipt, None)
    def scoring(i, ids):
        return grade(tok, ids, math["eos"], items[i].gold)
    return [(math, scoring), (mixed, lambda _, ids: "stopped" if ids[-1] in eos else "capped")]


def qualify(target, drafts, warm):
    result = []
    for _, prompt in warm:
        n = prompt.size(1)
        out = target(prompt, target.all_pos[None, :n], target.make_cache(), True, True, logits_to_keep=1)
        first = out.logits[:, -1].argmax(-1)
        tokens = torch.cat([prompt, first[:, None]], 1)
        status = check(drafts, tokens, out, n)
        for arm in ARMS:
            d = drafts[arm+"/chain"]
            deployed = d.propose(tokens, n)[0].ids[0].clone()
            _, direct = window(d, d.raw, first)
            status[arm] = int((deployed != direct[:len(deployed)]).sum())
        result.append(status)
    return result


def events(name, output):
    """Retain only aggregate counters and a digest in timed records."""
    items = output["events"]
    if name == SERIAL:
        if items or output["accepted"] or output["rounds"] != len(output["ids"])-1:
            raise ValueError("Unexpected serial events")
    else:
        arm, mode = name.split("/")
        depth = ARMS[arm][1]
        width = 31 if mode == "tree" else depth
        if (len(items) != output["rounds"] or sum(v[1] for v in items) != output["accepted"]
                or sum(v[2] for v in items) != len(output["ids"])-1 or
                any(k != width or not (0 <= h <= depth and 1 <= n <= h+1 and h <= n) or reused
                    for k, h, n, reused, *_ in items)):
            raise ValueError("Invalid horizon, accepted positions or number of calls")
    return dict(rounds=output["rounds"], accepted=output["accepted"],
                tail=sum(max(0, v[1]-7) for v in items), deep=sum(v[1] > 7 for v in items),
                trace=digest([v[:4] for v in items]))


def timed(target, group, cases, eos, data, dest):
    with (dest/"timing.jsonl").open("x") as out:
        for rep in (0, 1):
            for i, j, name in prompt_order(data, rep):
                row = run_one(target, group[name], name, cases[i], data["cap"], eos)
                append(out, make_record(name, rep, i, j, row["seconds"], row["ids"], data,
                                        **events(name, row)))
                if j+1 == len(group):
                    print("TIMED", data["workload"], rep, i, flush=True)


def measure(args, data, net, models, attention):
    from types import SimpleNamespace
    folder = args.out/data["workload"]
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder/"requests.json", data)
    copy, dest, info = begin(SimpleNamespace(out=folder, gpu=args.gpu, phase=None), "controlled")
    if copy != data:
        raise ValueError("Changed requests")
    def tensors(values):
        return [torch.tensor([x], device="cuda", dtype=torch.long) for x in values]
    warm = list(enumerate(tensors(data["warm"])))
    cases, eos = tensors(data["inputs"]), set(data["eos"])
    torch.cuda.reset_peak_memory_stats()
    target = CacheQwen(net, capacity=data["capacity"], fixed=True, ordered=True)
    target.uniform_norm = target.uniform_silu = True
    target.capture([1, 8, 16])
    target.capture_tree(k=31, shared=True)
    graph = methods(models, target, capture=True)
    group = {SERIAL: None, **graph}
    if list(group) != data["arms"]:
        raise ValueError("Wrong capture order")
    checks = dict(attention=attention, shared=qualify(target, graph, warm),
                  warm=warmup(target, group, warm, eos))
    print("QUALIFIED", checks["shared"], flush=True)
    timed(target, group, cases, eos, data, dest)
    info["timing_peak_bytes"] = torch.cuda.max_memory_allocated()
    with (dest/"paths.jsonl").open("x") as f:
        for i, prompt in enumerate(cases):
            for name, draft in graph.items():
                row = run_one(target, draft, name, prompt, data["cap"], eos, audit=True)
                append(f, dict(method=name, index=i, ids=row["ids"], events=row["events"]))
    checks["paths"] = sha_file(dest/"paths.jsonl")
    finish(dest, info, checks)


@torch.inference_mode()
def run(args):
    from .horizon_score import score
    source(args.root)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    models, receipt = load_pair(args, pilot=args.action == "pilot")
    both = panels(args, receipt)
    if args.action in ("pilot", "preflight"):
        for data, _ in both:
            print("PANEL", data["workload"], digest(data), data["capacity"], receipt)
        return
    if args.out is None or not args.gpu:
        raise ValueError("Select a single GPU and a private output folder")
    if args.action == "measure":
        args.out.mkdir(exist_ok=False, parents=True)
        attention = test_attention(shared=True, rows=32)
        net = target_model(both[0][0]["paths"]["target"], disable_mmap=True)
        student = {k: v.cuda() for k, v in models.items()}
        for data, _ in both:
            measure(args, data, net, student, attention)
    results = [score(args.out/data["workload"], data, grade_fn, args.gpu) for data, grade_fn in both]
    if len({(r["identity"]["uuid"], r["identity"]["slurm"], r["identity"]["release"]) for r in results}) != 1:
        raise ValueError("The comparison spans multiple training releases or GPU allocations")
    if any(not r["controlled_pass"] for r in results):
        raise ValueError("Review the qualification failures in score.json before reporting a speedup")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("pilot", "preflight", "measure", "score"))
    for key in ("root", "match", "study", "pair"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--dense", type=Path)
    p.add_argument("--parent", choices=SOURCES, required=True)
    p.add_argument("--gpu", choices=GPUS)
    run(p.parse_args())
