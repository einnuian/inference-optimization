"""Run pinned vLLM V2 and Qwen on non-H100 development hardware.

Each method owns an engine in a separate process. Calls return token IDs to
the host. We time the full synchronous call, including request scheduling.
The engine has prefix caching disabled and receives no scores or labels.
"""
from __future__ import annotations

import argparse
from collections import Counter
from importlib.metadata import version
import math
import os
from pathlib import Path
import time

from ..candidate_retention import sha_file, write_json
from ..qualify_released import peagle_build, PROMPTS
from .artifacts import device_info, digest, read, resolve, snapshot
from .math_panel import CAP, CAPACITY, grade, tokenize, verified
from .pilot import append

ENGINES = {"target": (None, 0), "dspark": ("dspark", 7), "dflash-author": ("dflash", 15)}
METRICS = ("num_drafts", "num_draft_tokens", "num_accepted_tokens")


def options(method, model_path, draft_path):
    name, width = ENGINES[method]
    opts = dict(model=str(model_path), tokenizer=str(model_path), dtype="bfloat16",
                tensor_parallel_size=1, trust_remote_code=False, max_model_len=CAPACITY,
                max_num_seqs=4, enable_prefix_caching=False, disable_log_stats=False,
                generation_config="vllm", load_format="safetensors", seed=42,
                async_scheduling=False)
    if bool(width) != bool(draft_path):
        raise ValueError("Expected one checkpoint per draft engine")
    if width:
        opts["speculative_config"] = dict(model=str(draft_path), method=name, parallel_drafting=True,
                                          num_speculative_tokens=width)
    return opts


def counters(llm):
    result = Counter()
    for metric in llm.get_metrics():
        prefix = "vllm:spec_decode_"
        key = metric.name.removesuffix("_total").removeprefix(prefix)
        if metric.name.startswith(prefix) and key in METRICS:
            result[key] += int(metric.value)
    return {key: result[key] for key in METRICS}


def check_usage(before, after, width):
    delta = {k: after[k]-before[k] for k in METRICS}
    rounds, proposed, accepted = (delta[k] for k in METRICS)
    if width == 0:
        if any(delta.values()):
            raise ValueError("Speculative activity in the serial control")
    elif not (rounds > 0 and 0 <= accepted <= proposed <= rounds*width and proposed >= width):
        raise ValueError(f"Missing or inconsistent native proposal counters: {delta}")
    return delta


def plan(n, repeat, batch):
    if n not in (4, 8, 16, 32) or repeat not in (0, 1) or batch not in (1, 4):
        raise ValueError("Expected paired repeats and balanced groups of four")
    seq = list(range(n))
    if repeat:
        seq.reverse()
    return [seq[j:j+batch] for j in range(0, n, batch)]


def call(llm, inputs, params, eos, cap):
    import torch
    prompts = [{"prompt_token_ids": list(x)} for x in inputs]
    torch.cuda.synchronize()
    tic = time.perf_counter()
    results = llm.generate(prompts, params, use_tqdm=False)
    outputs = [list(row.outputs[0].token_ids) for row in results]
    torch.cuda.synchronize()
    seconds = time.perf_counter()-tic
    if (not 0 < seconds < math.inf or len(outputs) != len(inputs)
            or len(set(row.request_id for row in results)) != len(results)):
        raise ValueError("Invalid time or request count")
    for row, prompt, ids in zip(results, inputs, outputs):
        if (not row.finished or list(row.prompt_token_ids) != prompt or len(row.outputs) != 1
                or not ids or len(ids) > cap or (len(ids) < cap and ids[-1] not in eos)
                or any(t in eos for t in ids[:-1])):
            raise ValueError("Invalid request identity or termination")
    return outputs, seconds


def warmup(engine, tok, params, eos, width):
    inputs = [tokenize(tok, t) for t in PROMPTS]
    before = counters(engine)
    outputs = []
    for prompt in inputs:
        y, _ = call(engine, [prompt], params, eos, 32)
        outputs.append(digest(y[0]))
    use = check_usage(before, counters(engine), width)
    # Cover all four simultaneous requests before recording any times.
    inputs += [tokenize(tok, t+" Please be concise.") for t in PROMPTS]
    group, _ = call(engine, inputs, params, eos, 32)
    return dict(input_digest=digest(inputs), single=outputs, four=[digest(y) for y in group], usage=use)


def run(args):
    if (os.environ.get("VLLM_USE_V2_MODEL_RUNNER") != "1"
            or os.environ.get("VLLM_WORKER_MULTIPROC_METHOD") != "spawn"):
        raise ValueError("Launch the pinned V2 runner in an isolated process")
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    identity = device_info(args.gpu)
    packages = {k: version(k) for k in ("vllm", "torch", "transformers", "speculators")}
    identity.update(runner="V2", packages=packages, patched_build=peagle_build(packages))
    method = args.method
    width = ENGINES[method][1]
    dest = args.out/method
    dest.mkdir(parents=True, exist_ok=False)
    path = snapshot(args.root)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    eos = sorted(read(path/"generation_config.json")["eos_token_id"])
    items = verified(args.root, tok, args.study)[:args.count] if args.count else []
    draft, rev = resolve(args.root, method) if width else (None, None)
    opts = options(method, path, draft)
    identity.update(inputs=digest([x.ids for x in items]), n=len(items), cap=CAP, eos=eos)
    print("ENGINE", method, width, packages, identity["gpu"], flush=True)
    result = dict(identity=identity, method=method, width=width, revision=rev, options=digest(opts))
    llm = LLM(**opts)
    def params(cap):
        return SamplingParams(temperature=0., max_tokens=cap, stop_token_ids=eos, detokenize=False)
    try:
        result["checks"] = warmup(llm, tok, params(32), eos, width)
        print("DRAFT", method, result["checks"]["usage"], flush=True)
        if args.count:
            before = counters(llm)
            sample = params(CAP)
            with (dest/"timing.jsonl").open("x") as stream:
                for rep in range(2):
                    for batch in ((1, 4) if rep == 0 else (4, 1)):
                        for g in plan(args.count, rep, batch):
                            ids, secs = call(llm, [items[j].ids for j in g], sample, eos, CAP)
                            records = [dict(index=j, tokens=len(y), output=digest(y),
                                       outcome=grade(tok, y, eos, items[j].gold))
                                       for j, y in zip(g, ids)]
                            append(stream, dict(batch=batch, repeat=rep, seconds=secs, responses=records))
                        print("MEASURED", method, rep, batch, flush=True)
            result["usage"] = check_usage(before, counters(llm), width)
            result["sha256"] = sha_file(dest/"timing.jsonl")
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=60)
    write_json(dest/"complete.json", result)


def comparison(out):
    runs = {m: read(out/m/"complete.json") for m in ENGINES}
    base = runs["target"]
    report = {}
    for method, record in runs.items():
        checks = record["checks"]
        if (record["method"] != method or record["width"] != ENGINES[method][1]
                or record["identity"] != base["identity"]
                or checks["input_digest"] != base["checks"]["input_digest"]):
            raise ValueError("Mismatched native hardware, requests or software")
        item = {}
        for field, n in (("single", 2), ("four", 4)):
            a, b = checks[field], base["checks"][field]
            if len(a) != n or len(b) != n:
                raise ValueError("Missing warmup outputs")
            item[field] = sum(x == y for x, y in zip(a, b))
        report[method] = dict(**item, usage=checks["usage"])
    return report


def main():
    ap = argparse.ArgumentParser()
    for key in ("root", "out", "study"):
        ap.add_argument("--"+key, type=Path, required=key != "study")
    ap.add_argument("--gpu", choices=("L40", "L40S", "A6000"), required=True)
    ap.add_argument("--method", choices=(*ENGINES, "compare"), required=True)
    ap.add_argument("--count", type=int, choices=(0, 4, 8, 16, 32), default=0)
    args = ap.parse_args()
    if bool(args.count) != bool(args.study):
        raise ValueError("Timed runs require the frozen overlap check")
    if args.method == "compare":
        matched = comparison(args.out)
        print("NATIVE AGREEMENT", matched, flush=True)
        write_json(args.out/"native.json", matched)
        return
    run(args)


if __name__ == "__main__":
    main()
