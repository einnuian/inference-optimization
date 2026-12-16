"""Cross the forced token with the way unmodified Qwen fills its cache.

The CPU pilot motivates this separate GPU diagnostic. No speculative decoding
runs in this experiment. The first different token has a common input history.
"""
from __future__ import annotations

import argparse
from itertools import product
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import GPUS, device_info, digest, target_model
from .cpu_quality import FROZEN
from .math_panel import grade, verified
from .native_panel import question_block
from .pilot import append
from .quality_cases import describe, first, intervention, study
from .quality_path import transformers_prefix
from .schedule_state import Boundary, PAIRS as CONTRASTS, SCHEDULES, continue_from, inspect

PRECISIONS = ("bf16", "upcast")
PAIRS = ((13, (334, 369)), (70, (702, 1030)))


def cases(study_cases):
    found = [(i, c, tuple(intervention(c))) for i, c in enumerate(study_cases) if intervention(c)]
    if tuple((len(c["history"]), ts) for i, c, ts in found) != PAIRS:
        raise ValueError("Expected the two recorded forks for question 4187")
    return found


def contrast(a, b):
    """Compare scores only while the two runs share every prior token."""
    x, y = a["completion"], b["completion"]
    start = a["start"]
    if (start != b["start"] or x[:start] != y[:start] or min(len(x), len(y)) <= start
            or len(a["scores"]) != len(x)-start or len(b["scores"]) != len(y)-start):
        raise ValueError("Invalid forced prefix or missing scores")
    j = first(x, y)
    if j == min(len(x), len(y)) and x != y:
        raise ValueError("Inconsistent stop rule")
    if x == y:
        if a["status"] != b["status"]:
            raise ValueError("Identical completions received different grades")
        return {"equal": True, "position": None, "changed_grade": False}
    sa, sb = a["scores"][j-start], b["scores"][j-start]
    if (sa["chosen"], sb["chosen"]) != (x[j], y[j]):
        raise ValueError("The recorded scores do not match the first difference")
    return dict(equal=False, position=j+1, shared=digest(x[:j]), changed_grade=a["status"] != b["status"],
                left=sa, right=sb)


def generate(net, prompt, supplied, data, schedule, states=None):
    from transformers import DynamicCache
    cache = DynamicCache()
    scores = []
    prefix = len(prompt)+len(supplied)
    def step(tokens):
        x = torch.tensor([tokens], device=net.device)
        state = net(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1)
        value = state.logits[0, -1]
        if cache.get_seq_length() < prefix:
            return int(value.argmax())
        if not scores and states is not None:
            if schedule in states:
                raise ValueError("Duplicate cache snapshot")
            states[schedule] = Boundary.capture(cache, prefix, len(tokens))
        scores.append(describe(value))
        return scores[-1]["chosen"]
    out = continue_from(step, prompt, supplied, data["eos"], data["cap"], schedule)
    if cache.get_seq_length() != len(prompt)+len(out)-1 or len(scores) != len(out)-len(supplied):
        raise ValueError("Unexpected cache or generated score count")
    return out, scores


def analyze(rows, *, cpu=False):
    precisions, repeats = (("bf16",), 1) if cpu else (PRECISIONS, 2)
    groups = {}
    for row in rows:
        k = (row["prefix"], row["forced"], row["precision"], row["schedule"], row["repeat"])
        if row["start"] != row["prefix"]+1 or row["completion"][row["prefix"]] != row["forced"]:
            raise ValueError("The forced token changed")
        if k in groups:
            raise ValueError("Duplicate intervention")
        groups[k] = row
    required = {(p, t, d, s, r) for p, ts in PAIRS for t, d, s, r in product(ts, precisions, SCHEDULES, range(repeats))}
    if set(groups) != required:
        raise ValueError("Missing intervention")
    evidence = {}
    for p, ts in PAIRS:
        for t in ts:
            arm = {}
            for d, s in product(precisions, SCHEDULES):
                a = groups[p, t, d, s, 0]
                b = groups[p, t, d, s, repeats-1]
                if not contrast(a, b)["equal"] or a["scores"] != b["scores"]:
                    raise ValueError("Repeat changed the token trace or scores")
                arm[d, s] = a
            evidence[f"{p}/{t}"] = dict(
                grades={f"{d}/{s}": row["status"] for (d, s), row in arm.items()},
                schedule={d: {a+"/"+b: contrast(arm[d, a], arm[d, b]) for a, b in CONTRASTS}
                          for d in precisions},
                precision={} if cpu else {s: contrast(*(arm[d, s] for d in PRECISIONS)) for s in SCHEDULES})
    return evidence


@torch.inference_mode()
def run(args):
    from transformers import AutoTokenizer
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.cpu:
        info = dict(cpu=torch.backends.cpu.get_cpu_capability(), torch=str(torch.__version__),
                    threads=torch.get_num_threads(), slurm=os.environ["SLURM_JOB_ID"],
                    release=os.environ["REUSE_COMMIT"])
    else:
        gpu = next(k for k, v in GPUS.items() if v == torch.cuda.get_device_name(0))
        info = device_info(gpu)
    data = study(args)
    if digest(data) != FROZEN:
        raise ValueError("The original study changed")
    target = data["paths"]["target"]
    tok = AutoTokenizer.from_pretrained(target, local_files_only=True, trust_remote_code=False)
    items = question_block(verified(args.root, tok, args.study), 24)
    if data["inputs"] != [x.ids for x in items]:
        raise ValueError("Changed development prompts")
    jobs = [(i, c, t, s) for i, c, ts in cases(data["cases"]) for t, s in product(ts, SCHEDULES)]
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out/"evidence.jsonl"
    write_json(args.out/"environment.json", dict(identity=info, study=FROZEN, pairs=PAIRS))
    print("DEVICE", info.get("gpu", "cpu"), info["slurm"], flush=True)
    net = target_model(target, device="cpu" if args.cpu else "cuda", disable_mmap=True)
    rows, decisions, boundary = [], {}, {}
    precisions = ("bf16",) if args.cpu else PRECISIONS
    orders = (jobs,) if args.cpu else (jobs, list(reversed(jobs)))
    with path.open("x") as log:
        for d in precisions:
            if d == "upcast":
                torch.cuda.empty_cache()
                net.float()
            dtype = torch.bfloat16 if d == "bf16" else torch.float32
            if {x.dtype for x in net.parameters()} != {dtype}:
                raise ValueError("Unexpected parameter precision")
            decisions[d] = {str(i): transformers_prefix(net, data["inputs"][c["index"]], c["history"])
                            for i, c, _ in cases(data["cases"])}
            write_json(args.out/f"decisions-{d}.json", decisions[d])
            for r, order in enumerate(orders):
                states = {}
                for i, c, t, s in order:
                    j = c["index"]
                    supplied = c["history"]+[t]
                    out, scores = generate(net, data["inputs"][j], supplied, data, s, states)
                    if len(states) == len(SCHEDULES):
                        name = f"{i}/{t}/{d}/{r}"
                        boundary[name] = inspect(states, len(data["inputs"][j])+len(supplied))
                        states.clear()
                    status = grade(tok, out, data["eos"], items[j].gold)
                    row = dict(case=i, forced=t, prefix=len(supplied)-1, start=len(supplied),
                               schedule=s, precision=d, repeat=r, status=status,
                               completion=out, scores=scores)
                    append(log, row)
                    rows.append(row)
                    print("RESULT", i, t, s, d, r, len(out), status, flush=True)
                if states:
                    raise ValueError("Unpaired cache schedule")
    evidence = analyze(rows, cpu=args.cpu)
    if len(boundary)*len(SCHEDULES) != len(rows):
        raise ValueError("Missing boundary diagnostics")
    write_json(args.out/"complete.json", dict(identity=info, sha256=sha_file(path), contrasts=evidence, decisions=decisions,
               cache=boundary, count=len(rows), peak=None if args.cpu else torch.cuda.max_memory_allocated()))
    print("COMPLETE", len(rows), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cpu", action="store_true")
    for name in ("root", "reference", "study", "out"):
        p.add_argument("--"+name, required=True, type=Path)
    run(p.parse_args())


if __name__ == "__main__":
    main()
