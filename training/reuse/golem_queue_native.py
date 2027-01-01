"""Submit the full development queue to SGLang with four running slots."""
from __future__ import annotations

import math

from . import group_native, native_engine, native_panel
from .artifacts import digest
from .golem_queue import COUNT, WARM_ORDER
from .math_panel import CAP
from .pilot import append


def warmups(warm):
    calls = group_native.warmups(warm)
    return [*calls, [calls[-1][i] for i in WARM_ORDER]]


def _indices(data, method, phase):
    if (data.get("profile") != "dspine-depth" or data.get("mirrored") is not True
            or method not in native_panel.engines("dspine-depth")
            or type(phase) is not int or phase not in (0, 1)
            or type(data.get("count")) is not int or data["count"] != COUNT
            or data["workload"] != "gsm8k" or data["cap"] != CAP
            or len(data["inputs"]) != COUNT or len({tuple(x) for x in data["inputs"]}) != COUNT
            or data["labels"] != list(map(str, range(8, 32)))):
        raise ValueError("Expected a mirrored SGLang run with 24 development requests")
    return list(range(COUNT))[::-1] if phase else list(range(COUNT))


def _checked(method, prompts, result, eos, cap):
    """Check the entire call against its ordered prompts and per-request metadata."""
    vectors = ("ids", "usage", "internal_first", "internal_elapsed")
    if (not isinstance(result, dict) or result.get("inputs") != digest(prompts)
            or type(result.get("seconds")) not in (float, int) or not 0 < result["seconds"] < math.inf
            or any(not isinstance(result.get(k), list) or len(result[k]) != len(prompts) for k in vectors)):
        raise ValueError("Changed native prompts, request count or wall time")
    if (any(t is not None for t in result["internal_first"])
            or any(t is not None and (type(t) not in (float, int) or not 0 < t < math.inf)
                   for t in result["internal_elapsed"])):
        raise ValueError("Invalid SGLang request clock")
    name = method.split("/")[1]
    for ids, usage in zip(result["ids"], result["usage"], strict=True):
        native_panel.validate_ids(ids, cap, eos)
        if (not isinstance(usage, dict) or set(usage) != {"rounds", "proposed", "accepted"}
                or any(type(x) is not int for x in usage.values())):
            raise ValueError("Expected integer SGLang counters for each request")
        native_engine.sgl_usage(dict(spec_verify_ct=usage["rounds"],
                                     spec_num_proposed_drafts=usage["proposed"],
                                     spec_num_correct_drafts=usage["accepted"]), len(ids), name)
        if name == "dspine" and len(ids) > 1 + usage["rounds"] + usage["accepted"]:
            raise ValueError("DSpine counters cannot account for all output tokens")
    return result


def validate(data, method, phase, rows, checks):
    indices = _indices(data, method, phase)
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(checks, list) or len(checks) != 4:
        raise ValueError("Expected four warmup calls and one timed queue")
    for prompts, result in zip(warmups(data["warm"]), checks, strict=True):
        _checked(method, prompts, result, data["eos"], 64)
    row = rows[0]
    if (not isinstance(row, dict) or row.get("method") != method
            or type(row.get("phase")) is not int or row["phase"] != phase
            or row.get("indices") != indices or any(type(i) is not int for i in row["indices"])):
        raise ValueError("Changed native queue method, phase or request order")
    _checked(method, [data["inputs"][i] for i in indices], row, data["eos"], data["cap"])


def run(args):
    method, phase = args.method, args.phase
    data, dest, info = native_panel.begin(args, method)
    if digest(data) != args.plan_sha:
        raise ValueError("Changed queue inputs before native startup")
    indices = _indices(data, method, phase)
    engine = native_engine.Sglang(method.split("/")[1], data["paths"], info)
    checks = []
    try:
        for prompts in warmups(data["warm"]):
            result = group_native.sglang_call(engine, prompts, data["eos"], 64)
            checks.append(_checked(method, prompts, result, data["eos"], 64))
        prompts = [data["inputs"][i] for i in indices]
        result = group_native.sglang_call(engine, prompts, data["eos"], data["cap"])
        row = dict(method=method, phase=phase, indices=indices, **result)
        validate(data, method, phase, [row], checks)
        with (dest/"timing.jsonl").open("x") as stream:
            append(stream, row)
    finally:
        engine.close()
    native_panel.finish(dest, info, checks)
