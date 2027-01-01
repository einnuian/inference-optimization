"""Time six complete waves, then replay each tree against individual Qwen answers."""
from __future__ import annotations

import torch

from ..candidate_retention import sha_file, write_json
from . import golem_study, queue_decode
from .artifacts import digest, source
from .golem_queue import COUNT, CROSSED, WARM_ORDER, methods
from .golem_study import BATCHED, SERIAL, read_rows
from .math_panel import CAP
from .native_panel import begin, finish
from .packet_layout import CAPACITY
from .pilot import append
from .queue_audit import reconstruct


def schedule(data):
    """Reject a changed wave or layout before allocating GPU memory or reading results."""
    indices = list(range(COUNT))
    arms = methods(data)
    expected = dict(count=COUNT, slots=4, mirrored=True, profile="dspine-depth", workload="gsm8k",
                    labels=list(map(str, range(8, 8+COUNT))), cap=CAP, methods=list(arms),
                    layouts={k: list(v) for k, v in arms.items()},
                    waves=[indices, indices[::-1]], controlled_order=[list(arms), list(reversed(arms))])
    if digest({k: data.get(k) for k in expected}) != digest(expected):
        raise ValueError("Changed Golem queue panel, layout or order")
    inputs, warm, eos = data["inputs"], data["warm"], data["eos"]
    if (len(inputs) != COUNT or len(warm) != 2
            or any(not isinstance(x, list) or not x or any(type(t) is not int or not 0 <= t < 151936 for t in x)
                   for x in inputs+warm+[eos])
            or len(set(map(tuple, inputs))) != COUNT
            or max(max(map(len, inputs)), sum(map(len, warm))) + CAP + 63 > CAPACITY):
        raise ValueError("Invalid queue prompts, stop tokens or context length")
    return [(name, phase, data["waves"][phase])
            for phase, methods in enumerate(data["controlled_order"]) for name in methods]


def header(data, method, phase, indices):
    inputs = data["inputs"]
    if phase is None and len(indices) == COUNT:
        a, b = data["warm"]
        inputs = [a, b, a+b, b+a]
    return dict(method=method, phase=phase, indices=indices, inputs=digest([inputs[i] for i in indices]))


def layout(name):
    return ("serial", queue_decode.SERIAL) if name == SERIAL else ("tree", queue_decode.CHAIN)


def decode(engine, data, prompts, drafts, eos, group, name, phase, indices, cap, audit, routes=None):
    batch = [prompts[i] for i in indices]
    if data.get("program") == CROSSED:
        if routes is None or set(routes) != set(methods(data)):
            raise ValueError("Missing queue verifier or draft selection")
        engine, batched = routes[name]
    else:
        batched = group if name == BATCHED else None
    result = queue_decode.run(engine, batch, drafts[name], *layout(name), cap, eos, audit=audit, group=batched)
    return dict(header(data, name, phase, indices), **result)


def check(data, row, name, phase, indices, cap, audit):
    expected = header(data, name, phase, indices)
    if any(k not in row for k in expected) or digest({k: row[k] for k in expected}) != digest(expected):
        raise ValueError("Changed Golem method, phase, request order or input digest")
    return reconstruct(row, len(indices), *layout(name), cap, set(data["eos"]), audit=audit)


def warmup(engine, data, warm, drafts, eos, group, routes=None):
    if not callable(group) or len(warm) != 4:
        raise ValueError("Expected the grouped drafter and all four qualified prompts")
    return [decode(engine, data, warm, drafts, eos, group, name, None, list(WARM_ORDER), 64, False, routes)
            for name in methods(data)]


def validate_warmup(data, checks):
    from .golem_cross import SOURCE
    for name, row in zip(methods(data), checks.get("queue_warm", []), strict=True):
        check(data, row, name, None, list(WARM_ORDER), 64, False)
        ids = row["ids"]
        if (digest(ids[:4]) != checks["warm"][SOURCE[name]]["ids"] or ids != [ids[i] for i in WARM_ORDER]):
            raise ArithmeticError("Queue warmup diverged from qualified Qwen answers")
        if not any(r[0] == 4 for r in row["rounds"]) or row["admitted"][-1][0] == 0:
            raise ValueError("Queue warmup must exercise four active slots and a subsequent refill")


def evaluate(folder, engine, data, prompts, drafts, eos, group, routes=None):
    waves = schedule(data)
    if not callable(group) or len(prompts) != COUNT or eos != set(data["eos"]):
        raise ValueError("Expected a grouped drafter and all registered queue inputs")
    singles = [(SERIAL, None, [i]) for i in range(COUNT)]
    for file, audit, order in (("timing.jsonl", False, waves), ("single.jsonl", True, singles),
                               ("paths.jsonl", True, waves)):
        with (folder/file).open("x") as stream:
            for name, phase, indices in order:
                row = decode(engine, data, prompts, drafts, eos, group, name, phase, indices, data["cap"], audit, routes)
                append(stream, row)
                if phase is not None:
                    print(file, phase, name, flush=True)


def reconcile(folder, data, rows):
    waves = schedule(data)
    singles = folder/"single.jsonl"
    paths = folder/"paths.jsonl"
    truth = []
    for i, row in zip(range(COUNT), read_rows(singles), strict=True):
        check(data, row, SERIAL, None, [i], data["cap"], True)
        truth.append(row["ids"][0])

    traces = []
    reference = {}
    for key, timed, replay in zip(waves, rows, read_rows(paths), strict=True):
        name, phase, indices = key
        compact = check(data, timed, *key, data["cap"], False)
        audited = check(data, replay, *key, data["cap"], True)
        expected = [truth[i] for i in indices]
        if timed["ids"] != expected or replay["ids"] != expected:
            raise ArithmeticError(f"Queue tokens differ from individual Qwen for {name} in phase {phase}")
        if compact != audited:
            raise ArithmeticError(f"Queue acceptance changed for {name} in phase {phase}")
        trace = dict(method=name, phase=phase, compact=digest(compact), full=digest(replay["steps"]))
        if data.get("program") == CROSSED:
            from .golem_cross import SOURCE
            schedule_digest = digest([trace["full"], replay["owners"], [x[0] for x in replay["admitted"]]])
            if reference.setdefault((SOURCE[name], phase), schedule_digest) != schedule_digest:
                raise ArithmeticError("Changing only the verifier changed the tree or refill schedule")
        traces.append(trace)
    return dict(single=sha_file(singles), paths=sha_file(paths), answers=digest(truth), traces=traces)


def validate(folder, data, rows, checks):
    if data.get("program") == CROSSED:
        from .golem_cross import validate_checks
        validate_checks(checks, include_wide=True)
    else:
        golem_study.validate_checks(checks)
    validate_warmup(data, checks)
    evidence = reconcile(folder, data, rows)
    if any(digest(checks.get(k)) != digest(v) for k, v in evidence.items()):
        raise ArithmeticError("Changed individual answers, queue paths or trace hashes")


@torch.inference_mode()
def run(args, data):
    schedule(data)
    source(args.root)
    plan, folder, info = begin(args, "controlled")
    if digest(plan) != digest(data):
        raise ValueError("Changed queue requests")
    write_json(folder/"requests.json", data)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    eos = set(data["eos"])
    warm = [torch.tensor([x], device="cuda") for x in data["warm"]]
    warm += [torch.cat([a, b], 1) for a, b in (warm, warm[::-1])]
    prompts = [torch.tensor([x], device="cuda") for x in data["inputs"]]
    engine, drafts, group, checks = golem_study.prepare(args.root, data, warm, eos)
    routes = None
    if data.get("program") == CROSSED:
        from .golem_cross import qualify
        routes = qualify(engine, drafts, group, warm, eos, checks, include_wide=True)
    checks["queue_warm"] = warmup(engine, data, warm, drafts, eos, group, routes)
    validate_warmup(data, checks)
    info.update(setup_peak=torch.cuda.max_memory_allocated())
    torch.cuda.reset_peak_memory_stats()
    evaluate(folder, engine, data, prompts, drafts, eos, group, routes)
    info.update(evaluation_peak=torch.cuda.max_memory_allocated())
    checks.update(reconcile(folder, data, read_rows(folder/"timing.jsonl")))
    finish(folder, info, checks)
