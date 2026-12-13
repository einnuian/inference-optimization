"""Measure a fixed, ready queue from one common arrival through its last answer."""
from __future__ import annotations

import math
from pathlib import Path
import time

import torch

from .group_parity import NAMES
from .artifacts import digest, source, target_model
from .joint import order_for
from .native_engine import Sglang
from .native_panel import MIXED, begin, finish, requests, validate_ids
from .paired_benchmark import PROFILES, WARM, batched, prepare, unpad
from .paired_decode import POLICIES
from .paired_native import call
from .pilot import append
from .rivals import load_rival
from . import slot_decode
from .stream_decode import generate
from .stream_probe import evidence

ARMS = ("transformers/pairs", *(mode+"/"+key for key in POLICIES for mode in ("pairs", "refill")))
SLOT_ARMS = ("transformers/four", *("slots/"+name for name in slot_decode.POLICIES))
GROUP_RULES = {**NAMES, "separate": "tree4"}
GROUP_ARMS = ("transformers/four", *("slots/"+name for name in GROUP_RULES))
NATIVE = ("sglang/target", "sglang/dspine")


def arms(limit, grouped=False):
    if type(grouped) is not bool or grouped and limit != 4:
        raise ValueError("Grouped projection requires four slots")
    if type(limit) is not int or limit not in (2, 4):
        raise ValueError("Unregistered queue size")
    return ARMS if limit == 2 else (GROUP_ARMS if grouped else SLOT_ARMS)


def controls(data):
    return arms(data["active_limit"], data.get("grouped", False))


def panel(root, study, count, profile, mirrored, *, limit=2, grouped=False):
    if (profile not in PROFILES or mirrored != (profile == "dspine-width")
            or count not in (8, MIXED)):
        raise ValueError("Use the development eight or the mixed thirty with the registered engine order")
    data = requests(root, study, count, profile, mirrored=mirrored)
    return dict(data, **({"grouped": True} if grouped else {}),
                active_limit=limit, controls=list(arms(limit, grouped)), admission="ready", orders=["forward", "reverse"])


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
            methods = order_for(controls(data), tag, rep) if method == "controlled" else (method,)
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
    if name not in (*controls(data), *NATIVE):
        raise ValueError("Method incompatible with queue size")
    if name in NATIVE:
        kind = "queue_return"
        if any(f != elapsed for f in finishes):
            raise ValueError("The synchronous SGLang call returns all answers together")
    elif name.startswith("transformers/"):
        size = data["active_limit"]
        kind = "pair_return" if size == 2 else "batch_return"
        if (sorted(finishes) != finishes
                or any(len(set(finishes[i:i+size])) != 1 for i in range(0, len(index), size))):
            raise ValueError("Each Transformers call returns a complete batch")
    else:
        kind = "host_tokens"
    return dict(method=name, repeat=rep, direction=direction, offset=i, seconds=elapsed,
                ids=outputs, details=details, endpoint=kind, finishes=finishes,
                prompts=digest([data["inputs"][j] for j in index]))


def measure(engine, drafts, name, prompts, cap, eos, *, audit=False):
    if name not in (*ARMS, *SLOT_ARMS, *GROUP_ARMS) or len(prompts) < 2 or len(prompts) % 2:
        raise ValueError("Expected a controlled method and an even number of prompts")
    size = 2 if name in ARMS else 4
    mode, policy = name.split("/")
    group = drafts[policy] if policy in ("shared", "individual", "separate") else None
    if group is not None:
        policy = GROUP_RULES[policy]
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
        for i in range(0, len(prompts), size):
            batch = prompts[i:i+size]
            ids, mask = batched(batch, stops[0])
            full = engine.target.generate(ids, attention_mask=mask, do_sample=False, use_cache=True,
                                          max_new_tokens=cap, pad_token_id=stops[0], eos_token_id=stops)
            if not torch.equal(ids, full[:, :ids.size(1)]):
                raise ValueError("Transformers changed an input")
            answers.extend(unpad(full[:, ids.size(1):].tolist(), cap, eos, stops[0]))
            finishes[i:i+len(batch)] = [time.perf_counter()-begin_time]*len(batch)
    elif mode == "slots":
        draft = slot_decode.POLICIES[policy].draft
        results, starts, calls = slot_decode.generate(engine, prompts, drafts[draft], policy,
                                                      cap, eos, audit=audit, finished=mark, group=group)
    else:
        results, starts, calls = generate(engine, prompts, drafts[POLICIES[policy]], policy,
                                           cap, eos, refill=mode == "refill", audit=audit, finished=mark)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-begin_time
    if mode == "transformers":
        return elapsed, answers, {}, finishes
    if mode == "slots":
        details = slot_decode.evidence(results, starts, calls, policy, cap, eos)
    else:
        details = evidence(results, starts, calls, cap, eos, policy, mode == "refill")
    return elapsed, [row[0] for row in results], details, finishes


def warm_queue(prompts, limit):
    if len(prompts) != 2:
        raise ValueError("Use the two frozen warmup prompts")
    return (prompts+prompts[::-1])*(limit//2)


def verify_warm(checks, limit=2, *, grouped=False):
    methods = arms(limit, grouped)
    if (set(checks) != set(methods) or any(len(v) != 2*limit for v in checks.values())
            or any(v != checks[methods[1]] for k, v in checks.items() if k != methods[0])
            or any(v != warm_queue(v[:2], limit) for v in checks.values())):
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
    limit = data["active_limit"]
    methods = controls(data)
    eos = set(data["eos"])
    warm = [torch.tensor([ids], device="cuda") for ids in data["warm"]]
    if limit == 4:
        from . import slot_graph, slot_parity
        engine, drafts = slot_graph.prepare(net, weights)
        info["arithmetic"] = slot_parity.probe(engine, warm)
        info["layouts"] = slot_graph.replay(engine, warm)
        slot_graph.validate(info["layouts"])
        if data.get("grouped"):
            from .group_graph import check
            info["projections"] = check(engine, drafts, warm)
    else:
        engine, drafts = prepare(net, weights)
        info["arithmetic"] = verify(engine, warm)
    checks = {}
    for name in methods:
        _, rows, _, _ = measure(engine, drafts, name, warm_queue(warm, limit), WARM, eos, audit=True)
        checks[name] = list(map(digest, rows))
    verify_warm(checks, limit, grouped=data.get("grouped", False))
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
    limit = data["active_limit"]
    warm = warm_queue(data["warm"], limit) if limit == 4 else data["warm"]
    engine = Sglang(args.method.split("/")[1], data["paths"], info, two_slots=limit == 2)
    try:
        _, answers, detail = call(engine, warm, WARM, data["eos"], queue=limit == 4)
        checks = [dict(input_digest=digest(p), output=digest(ids), **usage)
                  for p, ids, usage in zip(warm, answers, detail["usage"], strict=True)]
        with (dest/"timing.jsonl").open("x") as stream:
            for key in sequence(data, args.method, args.phase):
                prompts = [data["inputs"][i] for i in indices(data["count"], key[1])]
                sec, outputs, extra = call(engine, prompts, data["cap"], data["eos"], queue=True)
                append(stream, record(data, key, sec, outputs, extra, [sec]*len(outputs)))
    finally:
        engine.close()
    finish(dest, info, checks)
