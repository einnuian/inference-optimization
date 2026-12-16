"""Force each disputed token without rebuilding the incoming cache at the decision."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import digest, read, target_model
from .cpu_quality import FROZEN
from .fork_gpu import analyze, cases
from .math_panel import grade, verified
from .native_panel import question_block, validate_ids
from .pilot import append
from .prompt_width import DECISION, EVIDENCE, common, setup
from .quality_cases import describe, study

WIDTH = "aa1783d5137dd045ee543a9649e0b3b57297b4a5a6cb67c163fe8e418f77d030"
SOURCES = {"incremental": ("plain", "one"), "split": ("real", "joint")}


def continuation(step, cache, prompt, supplied, schedule, expected, forced, eos, cap):
    """Replay the first thirteen answer tokens in the registered grouping.

    Only position fourteen is fixed after the initial prefill. Verify that
    every free choice through position 46 matches the recorded common history.
    """
    index = len(supplied)
    if (index not in (46, 70) or len(prompt) != 76 or schedule not in SOURCES or
            index >= cap or any(x in eos for x in supplied) or
            (index == 46 and forced not in (27118, 566)) or
            (index == 70 and forced not in (702, 1030))):
        raise ValueError("Invalid intervention")
    def observed(tokens):
        value = step(tokens)
        n = cache.get_seq_length()-len(prompt)
        if 14 <= n < DECISION-1 and int(value.argmax()) != supplied[n]:
            raise ValueError("The natural trajectory diverged before token 47")
        return value
    value = setup(observed, cache, prompt, supplied[:DECISION-1], *SOURCES[schedule])
    if describe(value) != expected:
        raise ValueError("The choice at token 47 changed before the intervention")
    for t in supplied[DECISION-1:]:
        value = step([t])
    at_decision = describe(value)
    result = supplied+[forced]
    while len(result) < cap and result[-1] not in eos:
        result.append(int(step(result[-1:]).argmax()))
    validate_ids(result, cap, eos)
    if cache.get_seq_length() != len(prompt)+len(result)-1:
        raise ValueError("Trailing or missing positions")
    return dict(position=index+1, schedule=schedule, scores=at_decision, forced=forced,
                prefix=digest(supplied), completion=result)


def summarize(rows):
    groups = {(r["position"], r["schedule"], r["forced"]): r for r in rows}
    if len(groups) != len(rows) or len(rows) != 8:
        raise ValueError("Expected eight distinct conditions")
    result = {}
    for j, pair in ((47, (27118, 566)), (71, (702, 1030))):
        tab = [groups[j, mode, tok] for mode in SOURCES for tok in pair]
        if len({x["prefix"] for x in tab}) != 1:
            raise ValueError("The two schedules saw different tokens")
        for k in (0, 2):
            a, b = tab[k:k+2]
            if a["scores"] != b["scores"]:
                raise ValueError("The incoming state changed between forced choices")
        result[str(j)] = dict(grades=[x["status"] for x in tab],
                              same=[tab[i]["completion"] == tab[i+2]["completion"] for i in (0, 1)])
    return result


@torch.inference_mode()
def run(args):
    from transformers import AutoTokenizer, DynamicCache
    data = study(args)
    raw = args.previous/"evidence.jsonl"
    receipt = read(args.previous/"complete.json")
    if (digest(data) != FROZEN or sha_file(raw) != EVIDENCE or receipt["sha256"] != EVIDENCE
            or sha_file(args.width/"complete.json") != WIDTH):
        raise ValueError("Unverified prompt or incoming state")
    rows = [json.loads(s) for s in raw.read_text().splitlines()]
    if analyze(rows, cpu=True) != receipt["contrasts"]:
        raise ValueError("The incoming conditions changed")
    prefix, expected = common(rows)
    (_, early, _), (_, late, _) = cases(data["cases"])
    i = early["index"]
    if late["index"] != i or late["history"][:46] != prefix or late["history"][46] != 566:
        raise ValueError("Unexpected supplied history for token 71")
    info = dict(cpu=torch.backends.cpu.get_cpu_capability(), torch=str(torch.__version__),
                threads=torch.get_num_threads(), release=os.environ["REUSE_COMMIT"],
                job=os.environ["SLURM_JOB_ID"], previous=EVIDENCE, width=WIDTH)
    if any(info[k] != receipt["identity"][k] for k in ("cpu", "torch", "threads")):
        raise ValueError("The numerical environment changed")
    target = data["paths"]["target"]
    tok = AutoTokenizer.from_pretrained(target, local_files_only=True, trust_remote_code=False)
    question = question_block(verified(args.root, tok, args.study), 24)[i]
    if question.ids != data["inputs"][i]:
        raise ValueError("Changed question")
    net = target_model(target, device="cpu", disable_mmap=True)
    def step(tokens):
        out = net(input_ids=torch.tensor([tokens]), past_key_values=cache, use_cache=True, logits_to_keep=1)
        return out.logits[0, -1]
    out = []
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out/"evidence.jsonl"
    with path.open("x") as f:
        for supplied, choices in ((prefix, (27118, 566)), (late["history"], (702, 1030))):
            for mode in SOURCES:
                for t in choices:
                    cache = DynamicCache()
                    row = continuation(step, cache, question.ids, supplied, mode, expected[mode],
                                       t, data["eos"], data["cap"])
                    y = row["completion"]
                    row["status"] = grade(tok, y, data["eos"], question.gold)
                    if len(supplied) == 46 and t == expected[mode]["chosen"]:
                        previous, = [x for x in rows if x["forced"] == 369 and x["schedule"] == mode]
                        if previous["completion"] != y or previous["status"] != row["status"]:
                            raise ValueError("The natural branch did not reproduce")
                    append(f, row)
                    out.append(row)
                    print("CHOICE", len(supplied)+1, mode, row["scores"]["chosen"], t, len(y),
                          row["status"], flush=True)
    write_json(args.out/"complete.json", dict(identity=info, sha256=sha_file(path), results=summarize(out)))


def main():
    p = argparse.ArgumentParser()
    for k in ("root", "study", "previous", "width", "reference", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
