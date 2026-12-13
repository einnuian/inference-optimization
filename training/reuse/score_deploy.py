"""Profile Compact deployments separately on one warm Qwen verifier."""
from __future__ import annotations

from copy import deepcopy
import gc
import time
import weakref

import torch

from .artifacts import digest
from .native_panel import controlled_methods, make_record, official, validate_ids
from .pilot import run_one
from .score_benchmark import FOLDED, GRAPH, NAMES, REUSE, SOURCES, policy

METHODS = tuple(controlled_methods("scores"))
DIRECT = {FOLDED: "compact", REUSE: NAMES["scores"]}
PASSES = 4
SIZE = 8


def schedule():
    """Compare matched direct/accelerated pairs consecutively in both orders."""
    blocks = [[m] for m in METHODS if m[0] not in DIRECT]
    for name, p in METHODS:
        if name in DIRECT:
            j = blocks.index([(DIRECT[name], p)])
            blocks[j].append((name, p))
    for pair in range(PASSES//2):
        # A keyed sort gives a stable order without changing random generator state.
        mixed = sorted(blocks, key=lambda b: digest([20261213, pair, b]))
        seq = [m for block in mixed for m in (block if pair == 0 else block[::-1])]
        for reverse in (False, True):
            rep = 2*pair + int(reverse)
            for pos, method in enumerate(seq[::-1] if reverse else seq):
                yield rep, pos, method


def order(rep):
    return list(range(SIZE))[::(-1 if rep % 2 else 1)]


def measure(fn, cuda=torch.cuda, clock=time.perf_counter):
    cuda.synchronize()
    start = clock()
    value = fn()
    cuda.synchronize()
    return value, clock()-start


def build(method, models, decoder, net, *, cuda=torch.cuda, move=None):
    """Transfer exactly one checkpoint. Include projection creation in the builder."""
    name, p = method
    if method not in METHODS:
        raise ValueError("Unknown deployment")
    notes = dict(transfer_s=0., build_s=0., capture_s=0., projection_bytes=0, history_bytes=0)
    if name not in SOURCES:
        return (decoder if p == "serial" else net, None), notes
    cpu = models[SOURCES[name]]
    if any(t.is_cuda for t in (*cpu.parameters(), *cpu.buffers())):
        raise ValueError("All reference checkpoints must stay on the host")
    model = deepcopy(cpu)
    model, notes["transfer_s"] = measure(model.cuda if move is None else lambda: move(model), cuda)
    pair, notes["build_s"] = measure(lambda: policy(name, p, model, decoder, net), cuda)
    draft = pair[1]
    if name in DIRECT:
        notes["projection_bytes"] = draft.readout.nbytes
    if name == REUSE:
        notes["history_bytes"] = draft.readout.cache_bytes
    if p in GRAPH:
        _, notes["capture_s"] = measure(draft.capture, cuda)
    return pair, notes


def infer(method, engine, draft, prompt, cap, eos, *, audit):
    name, p = method
    if name == "transformers":
        return official(engine, None, p, prompt, cap, eos)
    return run_one(engine, draft, p, prompt, cap, set(eos), audit=audit)


def release(cuda=torch.cuda):
    cuda.synchronize()
    gc.collect()
    cuda.empty_cache()
    cuda.synchronize()
    return cuda.memory_allocated()


def block(rep, position, method, models, decoder, net, warm, cases, data, *, cuda=torch.cuda):
    """Measure one full deployment, then drop it before any other draft is loaded."""
    label = "/".join(method)
    base = release(cuda)
    cuda.reset_peak_memory_stats()
    (engine, draft), record = build(method, models, decoder, net, cuda=cuda)
    ref = weakref.ref(draft) if draft is not None else None
    record.update(method=label, repeat=rep, position=position, base_bytes=base,
                  ready_bytes=cuda.memory_allocated(), setup_peak_bytes=cuda.max_memory_allocated())
    eos = data["eos"]
    warmed = []
    for prompt in warm:
        result = infer(method, engine, draft, prompt, 32, eos, audit=True)
        validate_ids(result["ids"], 32, eos)
        warmed.append(digest(result["ids"]))
    cuda.synchronize()
    record.update(warm=warmed, warm_peak_bytes=cuda.max_memory_allocated(),
                  resident_bytes=cuda.memory_allocated())
    cuda.reset_peak_memory_stats()
    rows = []
    for j, i in enumerate(order(rep)):
        result = infer(method, engine, draft, cases[i], data["cap"], eos, audit=False)
        rows.append(make_record(label, rep, i, j, result["seconds"], result["ids"], data,
                                rounds=result["rounds"], accepted=result["accepted"],
                                trace=digest(result.get("events", []))))
    cuda.synchronize()
    record.update(request_peak_bytes=cuda.max_memory_allocated(),
                  request_reserved_bytes=cuda.max_memory_reserved())
    del engine, draft, result
    record["released_bytes"] = release(cuda)
    if ref is not None and ref() is not None:
        raise ValueError("A measured drafter survived into the next deployment")
    return record, rows
