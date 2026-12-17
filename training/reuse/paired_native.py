"""Submit ordinary Qwen and released DSpine pairs through the same SGLang API."""
from __future__ import annotations

import time

import torch

from .artifacts import digest
from .native_engine import Sglang, sgl_usage
from .native_panel import begin, finish, validate_ids
from .paired_benchmark import WARM, group_record, sequence
from .pilot import append


def call(engine, prompts, cap, eos, *, queue=False):
    size = len(prompts)
    if type(queue) is not bool or size not in ((8, 30) if queue else (2,)):
        raise ValueError("Use a pair, the arithmetic queue or the mixed queue")
    inputs = [list(x) for x in prompts]
    params = dict(temperature=0., max_new_tokens=cap, stop_token_ids=eos, ignore_eos=False,
                  no_stop_trim=True, skip_special_tokens=False)
    torch.cuda.synchronize()
    start = time.perf_counter()
    rows = engine.engine.generate(input_ids=inputs, sampling_params=params)
    outputs = [list(x["output_ids"]) for x in rows]
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    if len(outputs) != size or inputs != prompts:
        raise ValueError("Native engine changed the number or content of the prompts")
    usage = []
    for prompt, ids, row in zip(prompts, outputs, rows, strict=True):
        validate_ids(ids, cap, eos)
        meta = row["meta_info"]
        if (meta.get("prompt_tokens") != len(prompt) or meta.get("completion_tokens") != len(ids)
                or meta.get("cached_tokens", 0)):
            raise ValueError("Invalid native length or unexpected prompt reuse")
        usage.append(sgl_usage(meta, len(ids), engine.name))
    return elapsed, outputs, dict(usage=usage)


def measure(args):
    data, dest, info = begin(args, args.method)
    if args.method not in ("sglang/target", "sglang/dspine") or args.phase not in (0, 1):
        raise ValueError("Expected one native SGLang process per phase")
    engine = Sglang(args.method.split("/")[1], data["paths"], info)
    try:
        _, answers, detail = call(engine, data["warm"], WARM, data["eos"])
        checks = [dict(input_digest=digest(prompt), output=digest(ids), **counts)
                  for prompt, ids, counts in zip(data["warm"], answers, detail["usage"], strict=True)]
        with (dest/"timing.jsonl").open("x") as stream:
            for key in sequence(data, args.method, args.phase):
                prompts = [data["inputs"][i] for i in data["pairs"][key[1]]]
                result = call(engine, prompts, data["cap"], data["eos"])
                append(stream, group_record(data, key, *result))
    finally:
        engine.close()
    finish(dest, info, checks)
