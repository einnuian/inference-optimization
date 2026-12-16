"""Replay identical Qwen prefixes on CPU while the GPU experiments are queued."""
from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import digest, target_model
from .math_panel import grade, verified
from .native_panel import question_block, validate_ids
from .pilot import append
from .quality_cases import describe, intervention, study
from .quality_path import transformers_prefix

FROZEN = "00ba5d10946444b7022fddbce934277fabd6e3fd1c4bbbb7addca66ceb69cea3"


def complete(step, prompt, forced, eos, cap, fresh):
    """Compare fresh prefill with the cache built one forced token at a time."""
    if (not prompt or not 0 < len(forced) < cap or any(t in eos for t in forced)
            or type(fresh) is not bool):
        raise ValueError("The intervention requires a nonterminal supplied prefix")
    if fresh:
        nxt = step(prompt+forced)
    else:
        step(prompt)
        for token in forced:
            nxt = step([token])
    out = list(forced)
    while len(out) < cap:
        out.append(nxt)
        if nxt in eos or len(out) == cap:
            break
        nxt = step([nxt])
    validate_ids(out, cap, eos)
    return out


def forced_completion(net, prompt, supplied, eos, cap, fresh):
    from transformers import DynamicCache
    cache = DynamicCache()
    def step(tokens):
        x = torch.tensor([tokens])
        out = net(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1)
        return int(out.logits[0, -1].argmax())
    result = complete(step, prompt, supplied, eos, cap, fresh)
    if cache.get_seq_length() != len(prompt)+len(result)-1:
        raise ValueError("Cache position drifted during the intervention")
    return result


@torch.inference_mode()
def run(args):
    from transformers import AutoTokenizer, __version__ as transformers_version
    torch.manual_seed(42)
    data = study(args)
    if digest(data) != FROZEN:
        raise ValueError("Unexpected original quality panel")
    target = data["paths"]["target"]
    tok = AutoTokenizer.from_pretrained(target, local_files_only=True, trust_remote_code=False)
    items = question_block(verified(args.root, tok, args.study), 24)
    if [x.ids for x in items] != data["inputs"]:
        raise ValueError("Unexpected scoring inputs")
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out/"environment.json", dict(cases=FROZEN, cpu=torch.backends.cpu.get_cpu_capability(),
               torch=str(torch.__version__), transformers=transformers_version, threads=torch.get_num_threads(),
               release=os.environ["REUSE_COMMIT"], slurm=os.environ["SLURM_JOB_ID"]))
    net = target_model(target, device="cpu", disable_mmap=True)
    forced, checks, singles = [], [], []
    evidence = args.out/"evidence.jsonl"
    with evidence.open("x") as log:
        for i, case in enumerate(data["cases"]):
            j = case["index"]
            prompt = data["inputs"][j]
            history = case["history"]
            bf = transformers_prefix(net, prompt, history)
            checks.append(bf)
            row = dict(i=i, question=case["question"], kind=case["kind"], length=len(history),
                       choices=case["reached"], bf16=bf)
            append(log, row)
            print("PREFIX", i, case["kind"], case["question"], len(history),
                  bf["fresh"]["chosen"], bf["cached"]["chosen"], bf["cached"]["gap"], flush=True)
            for fresh in (False, True):
                for token in intervention(case):
                    out = forced_completion(net, prompt, history+[token], data["eos"], data["cap"], fresh)
                    status = grade(tok, out, data["eos"], items[j].gold)
                    record = dict(i=i, token=token, fresh=fresh, tokens=len(out), status=status, ids=digest(out))
                    append(log, dict(record, completion=out))
                    forced.append(record)
                    print("FORCED", i, token, fresh, status, len(out), flush=True)
        # These are the same pretrained parameters. Upcasting changes arithmetic precision.
        net.float()
        for i, case in enumerate(data["cases"]):
            inputs = data["inputs"][case["index"]]+case["history"]
            logits = net(input_ids=torch.tensor([inputs]), use_cache=False, logits_to_keep=1).logits
            if logits.dtype != torch.float32:
                raise ValueError("Expected upcast reference")
            decision = describe(logits[0, -1])
            singles.append(decision)
            append(log, dict(i=i, fp32=decision))
    if len(forced) != 8 or len(checks) != len(singles) or len(checks) != 61:
        raise ValueError("Incomplete CPU diagnostic")
    results = {}
    for case, bf, fp in zip(data["cases"], checks, singles, strict=True):
        a, b = bf["fresh"], bf["cached"]
        group = results.setdefault(case["kind"], Counter())
        group.update(probes=1, natural=int(bf["natural"]), cache_changes=int(a["chosen"] != b["chosen"]),
                     cached_ties=int(b["gap"] == 0), fresh_ties=int(a["gap"] == 0),
                     fp32_vs_cached=int(fp["chosen"] != b["chosen"]),
                     fp32_vs_fresh=int(fp["chosen"] != a["chosen"]))
    write_json(args.out/"complete.json", dict(evidence=sha_file(evidence), forced=forced, groups=results))
    print(results, flush=True)


def main():
    p = argparse.ArgumentParser()
    for name in ("root", "reference", "study", "out"):
        p.add_argument("--"+name, required=True, type=Path)
    run(p.parse_args())


if __name__ == "__main__":
    main()
