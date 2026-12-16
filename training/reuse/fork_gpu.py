"""Cross the forced token with the way unmodified Qwen fills its cache.

The CPU pilot motivates this separate GPU diagnostic. No speculative decoding
runs in this experiment. The first different token has a common input history.
"""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import GPUS, device_info, digest, target_model
from .cpu_quality import FROZEN, complete
from .math_panel import grade, verified
from .native_panel import question_block
from .pilot import append
from .quality_cases import describe, first, intervention, study
from .quality_path import transformers_prefix

SCHEDULES = ("incremental", "together")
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


def generate(net, prompt, supplied, data, fresh):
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
        scores.append(describe(value))
        return scores[-1]["chosen"]
    out = complete(step, prompt, supplied, data["eos"], data["cap"], fresh)
    if cache.get_seq_length() != len(prompt)+len(out)-1 or len(scores) != len(out)-len(supplied):
        raise ValueError("Unexpected cache or generated score count")
    return out, scores


def analyze(rows):
    groups = {}
    for row in rows:
        k = (row["prefix"], row["forced"], row["precision"], row["schedule"], row["repeat"])
        if row["start"] != row["prefix"]+1 or row["completion"][row["prefix"]] != row["forced"]:
            raise ValueError("The forced token changed")
        if k in groups:
            raise ValueError("Duplicate intervention")
        groups[k] = row
    required = {(p, t, d, s, r) for p, ts in PAIRS for t, d, s, r in product(ts, PRECISIONS, SCHEDULES, range(2))}
    if set(groups) != required:
        raise ValueError("Missing intervention")
    evidence = {}
    for p, ts in PAIRS:
        for t in ts:
            arm = {}
            for d, s in product(PRECISIONS, SCHEDULES):
                a, b = (groups[p, t, d, s, r] for r in range(2))
                if not contrast(a, b)["equal"] or a["scores"] != b["scores"]:
                    raise ValueError("Repeat changed the token trace or scores")
                arm[d, s] = a
            evidence[f"{p}/{t}"] = dict(
                grades={f"{d}/{s}": row["status"] for (d, s), row in arm.items()},
                schedule={d: contrast(*(arm[d, s] for s in SCHEDULES)) for d in PRECISIONS},
                precision={s: contrast(*(arm[d, s] for d in PRECISIONS)) for s in SCHEDULES})
    return evidence


@torch.inference_mode()
def run(args):
    from transformers import AutoTokenizer
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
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
    print("GPU", info["gpu"], info["slurm"], flush=True)
    net = target_model(target, disable_mmap=True)
    rows, decisions = [], {}
    with path.open("x") as log:
        for d in PRECISIONS:
            if d == "upcast":
                torch.cuda.empty_cache()
                net.float()
            dtype = torch.bfloat16 if d == "bf16" else torch.float32
            if {x.dtype for x in net.parameters()} != {dtype}:
                raise ValueError("Unexpected parameter precision")
            decisions[d] = {str(i): transformers_prefix(net, data["inputs"][c["index"]], c["history"])
                            for i, c, _ in cases(data["cases"])}
            write_json(args.out/f"decisions-{d}.json", decisions[d])
            for r, order in enumerate((jobs, list(reversed(jobs)))):
                for i, c, t, s in order:
                    j = c["index"]
                    supplied = c["history"]+[t]
                    out, scores = generate(net, data["inputs"][j], supplied, data, s == "together")
                    status = grade(tok, out, data["eos"], items[j].gold)
                    row = dict(case=i, forced=t, prefix=len(supplied)-1, start=len(supplied),
                               schedule=s, precision=d, repeat=r, status=status,
                               completion=out, scores=scores)
                    append(log, row)
                    rows.append(row)
                    print("RESULT", i, t, s, d, r, len(out), status, flush=True)
    evidence = analyze(rows)
    write_json(args.out/"complete.json", dict(identity=info, sha256=sha_file(path), contrasts=evidence, decisions=decisions,
               count=len(rows), peak=torch.cuda.max_memory_allocated()))
    print("COMPLETE", len(rows), flush=True)


def main():
    p = argparse.ArgumentParser()
    for name in ("root", "reference", "study", "out"):
        p.add_argument("--"+name, required=True, type=Path)
    run(p.parse_args())


if __name__ == "__main__":
    main()
