"""Send each development quartet to native SGLang and vLLM servers in both orders."""
from __future__ import annotations

import math
import time
import uuid

import torch

from .artifacts import digest
from .native_engine import Sglang, Vllm, sgl_usage
from .native_panel import begin, finish, validate_ids
from .packet_records import record, sequence
from .pilot import append
from .serving import check_usage, counters

NATIVE = ("sglang/target", "sglang/dspine", "vllm/target", "vllm/dspark")
WIDTH = dict(zip(NATIVE, (0, 15, 0, 7), strict=True))


def schedule():
    return [(k, 0) for k in NATIVE]+[("controlled", None)]+[(k, 1) for k in reversed(NATIVE)]


def order(data, method, phase):
    if method not in NATIVE or phase not in (0, 1):
        raise ValueError("Unknown engine or phase")
    return [k for k in sequence(data["labels"], [method]) if k[0] == phase]


def checked(method, prompts, result, eos, cap):
    outputs = result["ids"]
    sec = result["seconds"]
    if (not isinstance(sec, (float, int)) or not 0 < sec < math.inf or len(outputs) != len(prompts)
            or len(prompts) not in (1, 4) or result["inputs"] != digest(prompts)):
        raise ValueError("Missing request or elapsed time")
    for ids in outputs:
        validate_ids(ids, cap, eos)
    for name in ("internal_first", "internal_elapsed"):
        xs = result[name]
        if len(xs) != len(outputs) or any(t is not None and (type(t) not in (float, int)
                                        or not 0 < t < math.inf) for t in xs):
            raise ValueError("Invalid internal clock")
    w = WIDTH[method]
    stats = result["usage"]
    if method.startswith("sglang/"):
        if len(stats) != len(outputs) or any(t is not None for t in result["internal_first"]):
            raise ValueError("Unexpected SGLang timing or counter grouping")
        for row, answer in zip(stats, outputs, strict=True):
            a, b, c = row["rounds"], row["proposed"], row["accepted"]
            if (any(type(x) is not int for x in (a, b, c)) or b != w*a or not 0 <= c <= b
                    or not 0 <= a <= len(answer) or (w == 0 and a) or (w and len(answer) > 1 and not a)):
                raise ValueError("Incorrect SGLang proposal counts")
    else:
        if len(stats) != 1 or any(t is not None for t in result["internal_elapsed"]):
            raise ValueError("Expected one group delta for vLLM")
        rec = stats[0]
        if any(type(v) is not int for v in rec.values()):
            raise ValueError("Expected integer counters")
        check_usage(dict.fromkeys(rec, 0), rec, w if any(len(x)>1 for x in outputs) else 0)
    return result


def sglang_call(engine, prompts, eos, cap):
    inputs = [list(x) for x in prompts]
    request_ids = [uuid.uuid4().hex for _ in prompts]
    params = dict(temperature=0., max_new_tokens=cap, stop_token_ids=eos, ignore_eos=False,
                  no_stop_trim=True, skip_special_tokens=False)
    single = len(prompts) == 1
    kwargs = dict(input_ids=inputs[0] if single else inputs, sampling_params=params,
                  rid=request_ids[0] if single else list(request_ids))
    torch.cuda.synchronize()
    start = time.perf_counter()
    response = engine.engine.generate(**kwargs)
    rows = [response] if single else response
    outputs = [list(x["output_ids"]) for x in rows]
    torch.cuda.synchronize()
    seconds = time.perf_counter()-start
    if len(rows) != len(inputs) or inputs != prompts:
        raise ValueError("Changed SGLang request count or tokens")
    usage, internal = [], []
    for prompt, key, ids, row in zip(prompts, request_ids, outputs, rows, strict=True):
        meta = row["meta_info"]
        if (meta.get("id") != key or meta.get("prompt_tokens") != len(prompt)
                or meta.get("completion_tokens") != len(ids) or meta.get("cached_tokens", 0)):
            raise ValueError("SGLang reordered, cached or truncated a request")
        usage.append(sgl_usage(meta, len(ids), engine.name))
        internal.append(meta.get("e2e_latency"))
    # The nonstreaming response may arrive as a single output chunk.
    return dict(ids=outputs, seconds=seconds, inputs=digest(prompts), usage=usage,
                internal_elapsed=internal, internal_first=[None]*len(prompts))


def vllm_call(engine, prompts, eos, cap):
    from vllm import SamplingParams
    params = SamplingParams(temperature=0., max_tokens=cap, stop_token_ids=eos, detokenize=False)
    inputs = [{"prompt_token_ids": list(p)} for p in prompts]
    llm = engine.engine
    prior = counters(llm)
    torch.cuda.synchronize()
    start = time.perf_counter()
    rows = llm.generate(inputs, params, use_tqdm=False)
    outputs = [list(x.outputs[0].token_ids) for x in rows]
    torch.cuda.synchronize()
    seconds = time.perf_counter()-start
    if (len(rows) != len(inputs) or len({r.request_id for r in rows}) != len(rows)
            or any(not r.finished or list(r.prompt_token_ids) != p or len(r.outputs) != 1
                   or getattr(r, "num_cached_tokens", 0) for r, p in zip(rows, prompts, strict=True))):
        raise ValueError("vLLM changed the requests or reused a prompt")
    width = engine.width if any(len(x)>1 for x in outputs) else 0
    usage = [check_usage(prior, counters(llm), width)]
    metrics = [getattr(r, "metrics", None) for r in rows]
    if any(getattr(m, "is_corrupted", False) for m in metrics):
        raise ArithmeticError("Nonfinite vLLM scores")
    first = [getattr(m, "first_token_latency", None) or None for m in metrics]
    return dict(ids=outputs, seconds=seconds, inputs=digest(prompts), usage=usage,
                internal_first=first, internal_elapsed=[None]*len(prompts))


def warmups(warm):
    a, b = warm
    return [[a], [b], [a, b, a+b, b+a]]


def run(args):
    method = args.method
    data, dest, info = begin(args, method)
    keys = order(data, method, args.phase)
    kind, name = method.split("/")
    cls, call = (Sglang, sglang_call) if kind == "sglang" else (Vllm, vllm_call)
    eos = data["eos"]
    engine = cls(name, data["paths"], info)
    checks = []
    try:
        for inputs in warmups(data["warm"]):
            result = checked(method, inputs, call(engine, inputs, eos, 64), eos, 64)
            checks.append(result)
        with (dest/"timing.jsonl").open("x") as stream:
            for key in keys:
                inputs = [data["inputs"][i] for i in key[2]]
                result = call(engine, inputs, eos, data["cap"])
                checked(method, inputs, result, eos, data["cap"])
                append(stream, record(data, key, result))
                if len(inputs) == 4:
                    print("QUARTET", method, args.phase, key[2], flush=True)
    finally:
        engine.close()
    finish(dest, info, checks)
