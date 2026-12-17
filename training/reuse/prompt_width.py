"""Separate prompt grouping, answer grouping and output projection on question 4187."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from ..candidate_retention import sha_file, write_json
from .artifacts import digest, read, target_model
from .cpu_quality import FROZEN
from .fork_gpu import analyze, cases
from .quality_cases import describe, first, study
from .schedule_state import Boundary, compare

EVIDENCE = "e5475d1097333589f0c2c2c4562efee6be702ba0f5a0c2a1b829c44861b1c0ee"
SPLIT = 13
DECISION = 47


def common(rows):
    selected = [x for x in rows if (x["prefix"], x["forced"]) == (SPLIT, 369)]
    by = {x["schedule"]: x for x in selected}
    if len(selected) != 3 or set(by) != {"incremental", "split", "together"}:
        raise ValueError("Missing cache conditions")
    a, b = by["incremental"], by["split"]
    start = DECISION-1
    if (first(a["completion"], b["completion"]) != start or
            a["status"] != "correct" or b["status"] != "wrong" or
            b["completion"] != by["together"]["completion"]):
        raise ValueError("The target answer difference changed")
    return a["completion"][:start], {k: by[k]["scores"][start-SPLIT-1] for k in ("incremental", "split")}


def setup(step, cache, prompt, history, source, mode):
    """Compute the prompt alone or crop a longer prefill to the identical prompt.

    Each of the three wider prefills appends exactly thirteen positions. The
    suffix contents vary while the length and positions stay fixed. The crop
    discards the whole suffix before any answer token is evaluated again.
    """
    if len(history) != DECISION-1 or len(prompt) != 76 or source not in ("plain", "real", "other", "zero"):
        raise ValueError("Unexpected prompt or supplied history")
    early = history[:SPLIT]
    extra = dict(plain=[], real=early, other=[(t+317)%151936 for t in early], zero=[0]*SPLIT)[source]
    step(prompt+extra)
    if cache.get_seq_length() != len(prompt)+len(extra):
        raise ValueError("Invalid prompt processing")
    if mode == "joint":
        if source != "real":
            raise ValueError("Joint replay needs the original answer tokens")
    else:
        if extra:
            cache.crop(len(prompt))
        if cache.get_seq_length() != len(prompt):
            raise ValueError("Failed to remove temporary suffix")
        if mode == "one":
            for token in early:
                step([token])
        elif mode == "block":
            step(early)
        else:
            raise ValueError("Unknown replay order")
    if cache.get_seq_length() != len(prompt)+SPLIT:
        raise ValueError("Wrong prompt boundary")
    value = None
    for token in history[SPLIT:]:
        value = step([token])
    if cache.get_seq_length() != len(prompt)+len(history):
        raise ValueError("Incorrect common history")
    return value


def projection(head, hidden, logits, wide):
    """Replay the final readout on the exact state reaching the BF16 head."""
    if hidden.shape != (1, 1, head.in_features) or hidden.dtype != torch.bfloat16:
        raise ValueError("Expected the final normalized state only")
    if not torch.equal(head(hidden)[0, -1], logits):
        raise ValueError("Original readout is not reproducible")
    fp = F.linear(hidden.float(), wide)[0, -1]
    rounded = fp.bfloat16()
    return dict(original=describe(logits), fp32_head=describe(fp), rounded=describe(rounded),
                rounding_changes=int((rounded != logits).sum()),
                max_abs_rounding=float((rounded.float()-logits.float()).abs().max()))


def history(cache, n, width):
    """Copy only the prompt region, excluding the supplied answer."""
    if cache.get_seq_length() < n:
        raise ValueError("Missing prompt")
    def matrix(name):
        return torch.cat([getattr(layer, name)[:, :, :n] for layer in cache.layers], 0)
    return Boundary(matrix("keys"), matrix("values"), width)


def replay(net, wide, prompt, supplied, source, mode):
    from transformers import DynamicCache
    cache = DynamicCache()
    head = net.get_output_embeddings()
    def capture(module, inputs):
        nonlocal hidden
        hidden = inputs[0]
    hidden = None
    hook = head.register_forward_pre_hook(capture)
    try:
        def step(tokens):
            out = net(input_ids=torch.tensor([tokens]), past_key_values=cache, use_cache=True, logits_to_keep=1)
            return out.logits[0, -1]
        logits = setup(step, cache, prompt, supplied, source, mode)
    finally:
        hook.remove()
    score = projection(head, hidden, logits, wide)
    initial = history(cache, len(prompt), len(prompt)+(0 if source == "plain" else SPLIT))
    final = Boundary.capture(cache, len(prompt)+len(supplied), 1)
    return score, initial, final


def equal(a, b):
    return torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)


@torch.inference_mode()
def run(args):
    raw = args.previous/"evidence.jsonl"
    before = read(args.previous/"complete.json")
    if sha_file(raw) != EVIDENCE or before["sha256"] != EVIDENCE or before["count"] != 12:
        raise ValueError("Expected the verified CPU pilot")
    rows = [json.loads(s) for s in raw.read_text().splitlines()]
    if analyze(rows, cpu=True) != before["contrasts"]:
        raise ValueError("The interventions did not reproduce")
    supplied, expected = common(rows)
    data = study(args)
    if digest(data) != FROZEN:
        raise ValueError("The original prompt changed")
    _, c, _ = cases(data["cases"])[0]
    prompt = data["inputs"][c["index"]]
    if supplied[:SPLIT+1] != c["history"]+[369]:
        raise ValueError("The supplied branch changed")
    env = dict(release=os.environ["REUSE_COMMIT"], job=os.environ["SLURM_JOB_ID"],
               cpu=torch.backends.cpu.get_cpu_capability(), torch=str(torch.__version__),
               threads=torch.get_num_threads(), prior=EVIDENCE)
    if any(env[k] != before["identity"][k] for k in ("threads", "cpu", "torch")):
        raise ValueError("Changed processor or PyTorch execution environment")
    args.out.mkdir(parents=True, exist_ok=False)
    net = target_model(data["paths"]["target"], device="cpu", disable_mmap=True)
    wide = net.get_output_embeddings().weight.float()
    results, states, prefixes = {}, {}, {}
    for source, mode in [("real", "joint"), ("plain", "one"), ("plain", "block"),
                         ("real", "one"), ("real", "block"), ("zero", "one"), ("other", "one")]:
        k = source+"/"+mode
        score, pre, post = replay(net, wide, prompt, supplied, source, mode)
        results[k], prefixes[k], states[k] = score, pre, post
        print("READOUT", k, [(score[m]["chosen"], score[m]["gap"]) for m in
                             ("original", "fp32_head", "rounded")], score["rounding_changes"], flush=True)
    if (results["real/joint"]["original"] != expected["split"]
            or results["plain/one"]["original"] != expected["incremental"]):
        raise ValueError("The two recorded decisions did not reproduce")
    for name, state in prefixes.items():
        ref = "plain/one" if name.startswith("plain/") else "real/joint"
        if not equal(state, prefixes[ref]):
            raise ValueError("A change to later tokens changed the same-width prompt cache")
    for name in ("zero/one", "other/one"):
        if not equal(states[name], states["real/one"]) or results[name] != results["real/one"]:
            raise ValueError("Discarded token content affected the common history")
    checks = {"prompt": compare(prefixes["plain/one"], prefixes["real/joint"])}
    for a, b in (("plain/one", "real/one"), ("plain/one", "plain/block"),
                 ("real/one", "real/block"), ("real/block", "real/joint")):
        checks[a+"-to-"+b] = compare(states[a], states[b])
    write_json(args.out/"complete.json", dict(identity=env, given=digest(supplied), decision=DECISION,
               prompt_tokens=len(prompt), comparisons=checks, scores=results, content_control=True))


def main():
    p = argparse.ArgumentParser()
    for k in ("root", "study", "previous", "reference", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
