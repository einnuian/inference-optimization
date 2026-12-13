"""Measure a fixed, ready queue from one common arrival through its last answer."""
from __future__ import annotations

import math
from pathlib import Path
import time

import torch

from .artifacts import digest, source, target_model
from .joint import order_for
from .native_engine import Sglang
from .native_panel import MIXED, begin, finish, requests, validate_ids
from .paired_benchmark import PROFILES, WARM, batched, prepare, unpad
from .paired_decode import POLICIES
from .paired_native import call
from .pilot import append
from .rivals import load_rival
from .stream_decode import generate
from .stream_probe import evidence

ARMS = ("transformers/pairs", *(mode+"/"+key for key in POLICIES for mode in ("pairs", "refill")))
NATIVE = ("sglang/target", "sglang/dspine")


def panel(root, study, count, profile, mirrored):
    if (profile not in PROFILES or mirrored != (profile == "dspine-width")
            or count not in (8, MIXED)):
        raise ValueError("Use the development eight or the mixed thirty with the registered engine order")
    data = requests(root, study, count, profile, mirrored=mirrored)
    return dict(data, active_limit=2, controls=list(ARMS), admission="ready", orders=["forward", "reverse"])


def indices(count, direction):
    if direction not in ("forward", "reverse"):
        raise ValueError("Unregistered request order")
    return list(range(count)) if direction == "forward" else list(reversed(range(count)))


def sequence(data, method, phase):
    """Each order occurs twice with complementary method positions."""
    if (method == "controlled" and phase is not None
            or method in NATIVE and phase not in (0, 1) or method not in ("controlled", *NATIVE)):
        raise ValueError("Invalid process phase")
    for rep in (0, 1) if method == "controlled" else (phase,):
        for direction in (data["orders"] if rep == 0 else data["orders"][::-1]):
            tag = [*data["labels"], direction]
            methods = order_for(ARMS, tag, rep) if method == "controlled" else (method,)
            for i, name in enumerate(methods):
                yield rep, direction, i, name


def record(data, key, elapsed, outputs, details, finishes):
    rep, direction, i, name = key
    index = indices(data["count"], direction)
    if (not math.isfinite(elapsed) or elapsed <= 0 or len(outputs) != len(index)
            or len(finishes) != len(index) or any(not 0 < f <= elapsed for f in finishes)):
        raise ValueError("Expected a positive elapsed time and a finish for every input")
    for ids in outputs:
        validate_ids(ids, data["cap"], data["eos"])
    if name in NATIVE:
        kind = "queue_return"
        if any(f != elapsed for f in finishes):
            raise ValueError("The synchronous SGLang call returns all answers together")
    elif name == "transformers/pairs":
        kind = "pair_return"
        if sorted(finishes) != finishes or finishes[::2] != finishes[1::2]:
            raise ValueError("Each Transformers call returns one pair")
    else:
        kind = "host_tokens"
    return dict(method=name, repeat=rep, direction=direction, offset=i, seconds=elapsed,
                ids=outputs, details=details, endpoint=kind, finishes=finishes,
                prompts=digest([data["inputs"][j] for j in index]))


def measure(engine, drafts, name, prompts, cap, eos, *, audit=False):
    if name not in ARMS or len(prompts) < 2 or len(prompts) % 2:
        raise ValueError("Expected a controlled method and complete pairs")
    mode, policy = name.split("/")
    finishes = [None]*len(prompts)
    stops = sorted(eos)

    def mark(i):
        if finishes[i] is not None:
            raise ValueError("Duplicate completion event")
        finishes[i] = time.perf_counter()-begin_time

    torch.cuda.synchronize()
    begin_time = time.perf_counter()
    if mode == "transformers":
        answers = []
        for i in range(0, len(prompts), 2):
            ids, mask = batched(prompts[i:i+2], stops[0])
            full = engine.target.generate(ids, attention_mask=mask, do_sample=False, use_cache=True,
                                          max_new_tokens=cap, pad_token_id=stops[0], eos_token_id=stops)
            if not torch.equal(ids, full[:, :ids.size(1)]):
                raise ValueError("Transformers changed an input")
            answers.extend(unpad(full[:, ids.size(1):].tolist(), cap, eos, stops[0]))
            finishes[i] = finishes[i+1] = time.perf_counter()-begin_time
    else:
        results, starts, calls = generate(engine, prompts, drafts[POLICIES[policy]], policy,
                                           cap, eos, refill=mode == "refill", audit=audit, finished=mark)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-begin_time
    if mode == "transformers":
        return elapsed, answers, {}, finishes
    details = evidence(results, starts, calls, cap, eos, policy, mode == "refill")
    return elapsed, [row[0] for row in results], details, finishes


def verify_warm(checks):
    if (set(checks) != set(ARMS) or any(len(v) != 4 for v in checks.values())
            or any(v != checks["pairs/serial"] for k, v in checks.items() if k != "transformers/pairs")
            or any(v != v[::-1] for v in checks.values())):
        raise ValueError("Unstable output on repeated warmup requests or changed controlled tokens")


@torch.inference_mode()
def controlled(args):
    from .paired_parity import verify
    data, dest, info = begin(args, "controlled")
    info.setdefault("phase", None)
    info.setdefault("begin_ns", time.monotonic_ns())
    source(args.root)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    net = target_model(Path(data["paths"]["target"]), disable_mmap=True)
    weights, rev = load_rival(args.root, "dspine", net)
    if rev != Path(data["paths"]["dspine"]).name:
        raise ValueError("Changed DSpine revision")
    info["weights"] = {"dspine": rev}
    engine, drafts = prepare(net, weights)
    eos = set(data["eos"])
    warm = [torch.tensor([ids], device="cuda") for ids in data["warm"]]
    info["arithmetic"] = verify(engine, warm)
    checks = {}
    for name in ARMS:
        _, rows, _, _ = measure(engine, drafts, name, warm+warm[::-1], WARM, eos, audit=True)
        checks[name] = list(map(digest, rows))
    verify_warm(checks)
    cases = [torch.tensor([ids], device="cuda") for ids in data["inputs"]]
    torch.cuda.reset_peak_memory_stats()
    with (dest/"timing.jsonl").open("x") as stream:
        for key in sequence(data, "controlled", None):
            prompts = [cases[j] for j in indices(len(cases), key[1])]
            result = measure(engine, drafts, key[-1], prompts, data["cap"], eos)
            append(stream, record(data, key, *result))
            print("QUEUE", key, result[0], flush=True)
    info["peak_allocated"] = torch.cuda.max_memory_allocated()
    finish(dest, info, checks)


def native(args):
    data, dest, info = begin(args, args.method)
    if args.method not in NATIVE or args.phase not in (0, 1):
        raise ValueError("Use a fresh SGLang process for each phase")
    engine = Sglang(args.method.split("/")[1], data["paths"], info, two_slots=True)
    try:
        _, answers, detail = call(engine, data["warm"], WARM, data["eos"])
        checks = [dict(input_digest=digest(p), output=digest(ids), **usage)
                  for p, ids, usage in zip(data["warm"], answers, detail["usage"], strict=True)]
        with (dest/"timing.jsonl").open("x") as stream:
            for key in sequence(data, args.method, args.phase):
                prompts = [data["inputs"][i] for i in indices(data["count"], key[1])]
                sec, outputs, extra = call(engine, prompts, data["cap"], data["eos"], queue=True)
                append(stream, record(data, key, sec, outputs, extra, [sec]*len(outputs)))
    finally:
        engine.close()
    finish(dest, info, checks)
