"""Measure two completions from one arrival time through the later stop.

The isolated comparison holds draft state, host decisions, and attention
ownership fixed. Only the dense projections share work. Independent decodes
use the earlier one-request kernels on the same allocation.
"""
from __future__ import annotations

from pathlib import Path
import time
from types import SimpleNamespace

import torch

from .artifacts import digest, source, target_model
from .graphdraft import GraphDraft, GraphTree
from .joint import order_for
from .native_panel import LIMIT, begin, finish, requests, validate_ids
from .paired_decode import POLICIES, generate
from .paired_probe import summarize
from .paired_latency import trace
from .paired_qwen import PairedQwen
from .pilot import append, run_one
from .rivals import load_rival

SINGLE = ("serial", "chain", "depth31")
ARMS = ("transformers/batch", *("successive/"+k for k in SINGLE),
        *(mode+"/"+k for k in POLICIES for mode in ("separate", "joint")))
PROFILES = ("width", "dspine-width")
WARM = 64


def panel(root, study, count, profile, mirrored):
    if profile not in PROFILES or mirrored != (profile == "dspine-width") or count not in (8, 24):
        raise ValueError("Use groups of two from the development eight or the remaining 24")
    data = requests(root, study, count, profile, mirrored=mirrored)
    return dict(data, pairs=[list(range(i, i+2)) for i in range(0, count, 2)],
                controls=list(ARMS), latency=True)


def sequence(data, method, phase):
    """Reverse both the order of the groups and method offsets on the second pass."""
    for rep in (0, 1) if method == "controlled" else (phase,):
        for i in range(len(data["pairs"])) if rep == 0 else reversed(range(len(data["pairs"]))):
            label = [data["labels"][j] for j in data["pairs"][i]]
            names = order_for(ARMS, label, rep) if method == "controlled" else (method,)
            for j, name in enumerate(names):
                yield rep, i, j, name


def group_record(data, key, elapsed, ids, details):
    rep, i, offset, name = key
    if len(ids) != 2 or not 0 < elapsed < float("inf"):
        raise ValueError("Require one elapsed duration for two answers")
    for row in ids:
        validate_ids(row, data["cap"], data["eos"])
    index = data["pairs"][i]
    return dict(method=name, repeat=rep, group=i, order=offset, seconds=elapsed, ids=ids,
                prompts=digest([data["inputs"][j] for j in index]), details=details)


def shapes(engine):
    for width in (1, 16, 32, 64):
        for group in ((0,), (1,)) if width == 64 else ((0,), (1,), (0, 1)):
            device = engine.banks[0].all_pos.device
            blocks = []
            for owner in group:
                ids = torch.zeros(1, width, dtype=torch.long, device=device)
                tree = None
                if width > 16:
                    depth = torch.arange(1, width, device=device)[None]
                    tree = SimpleNamespace(depth=depth, visible=depth[:, None] <= depth[:, :, None])
                blocks.append(engine.block(owner, ids, 1, tree))
            yield blocks


def prepare(net, weights):
    engine = PairedQwen(net, LIMIT)
    for bank in engine.banks:
        bank.uniform_norm = bank.uniform_silu = True
    bank = engine.banks[0]
    bank.capture((1, 16))
    bank.capture_tree(k=31, shared=True)
    for blocks in shapes(engine):
        engine.capture(blocks)
    drafts = {None: (None, None)}
    for name in POLICIES.values():
        if name in drafts:
            continue
        cls = GraphTree if name.startswith("graph-tree-") else GraphDraft
        pair = tuple(cls(weights, "dspine", name, net, LIMIT) for _ in range(2))
        for draft in pair:
            draft.capture()
        drafts[name] = pair
    return engine, drafts


def batched(prompts, pad):
    size = max(p.size(1) for p in prompts)
    ids = prompts[0].new_full((len(prompts), size), pad)
    mask = torch.zeros_like(ids)
    for i, p in enumerate(prompts):
        ids[i, -p.size(1):] = p[0]
        mask[i, -p.size(1):] = 1
    return ids, mask


def unpad(rows, cap, eos, pad):
    result = []
    for row in rows:
        n = next((j+1 for j, t in enumerate(row) if t in eos), len(row))
        if any(t != pad for t in row[n:]):
            raise ValueError("Unexpected tokens after a completed answer")
        validate_ids(row[:n], cap, eos)
        result.append(row[:n])
    return result


def measure(engine, drafts, name, prompts, cap, eos, *, audit=False, mark=None):
    mode, policy = name.split("/")
    if mode == "transformers":
        stops = sorted(eos)
        ids, mask = batched(prompts, stops[0])
        torch.cuda.synchronize()
        start = time.perf_counter()
        full = engine.target.generate(ids, attention_mask=mask, do_sample=False, use_cache=True,
                                      max_new_tokens=cap, pad_token_id=stops[0], eos_token_id=stops)
        rows = full[:, ids.size(1):].tolist()
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        if not torch.equal(ids, full[:, :ids.size(1)]):
            raise ValueError("Transformers changed a prompt")
        return elapsed, unpad(rows, cap, eos, stops[0]), {}
    states = drafts[POLICIES[policy]]
    if mode == "successive":
        # Retain the original sum, then measure both return times on a second pass.
        if mark is not None:
            torch.cuda.synchronize()
            start = time.perf_counter()
        rows = []
        for i, p in enumerate(prompts):
            rows.append(run_one(engine.banks[0], states[0], POLICIES[policy] or policy, p, cap, eos, audit))
            if mark is not None:
                mark(i, time.perf_counter()-start)
        elapsed = time.perf_counter()-start if mark is not None else sum(x["seconds"] for x in rows)
        return (elapsed, [x["ids"] for x in rows],
                dict(rounds=[x["rounds"] for x in rows], accepted=[x["accepted"] for x in rows]))
    joint = mode == "joint"
    torch.cuda.synchronize()
    start = time.perf_counter()
    when = None if mark is None else lambda i: mark(i, time.perf_counter()-start)
    pair, calls = generate(engine, prompts, states, policy, cap, eos, joint=joint, audit=audit,
                           finished=when)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    stats = summarize(pair, calls, cap, eos, policy, joint)
    return elapsed, [x[0] for x in pair], dict(stats=stats, steps=[[s[:4] for s in steps] for _, steps in pair])


def verify_warm(checks):
    if set(checks) != set(ARMS) or any(len(row) != 2 for row in checks.values()):
        raise ValueError("Missing control warmup")
    for method, outputs in checks.items():
        if method != "transformers/batch" and outputs != checks["successive/serial"]:
            raise ValueError(f"Warmup tokens differ from fixed serial Qwen for {method}")


@torch.inference_mode()
def controlled(args):
    data, dest, info = begin(args, "controlled")
    info.setdefault("phase", None)
    info.setdefault("begin_ns", time.monotonic_ns())
    source(args.root)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    net = target_model(Path(data["paths"]["target"]), disable_mmap=True)
    weights, rev = load_rival(args.root, "dspine", net)
    if rev != Path(data["paths"]["dspine"]).name:
        raise ValueError("Released DSpine revision changed")
    info["weights"] = {"dspine": rev}
    engine, drafts = prepare(net, weights)
    eos = set(data["eos"])

    def tensors(rows):
        return [torch.tensor([ids], device="cuda") for ids in rows]

    from .paired_parity import verify
    warm = tensors(data["warm"])
    info["arithmetic"] = verify(engine, warm)
    checks = {}
    for method in ARMS:
        _, outputs, _ = measure(engine, drafts, method, warm, WARM, eos, audit=True)
        checks[method] = list(map(digest, outputs))
    verify_warm(checks)
    cases = tensors(data["inputs"])
    torch.cuda.reset_peak_memory_stats()
    with (dest/"timing.jsonl").open("x") as stream:
        for key in sequence(data, "controlled", None):
            rep, i, offset, name = key
            prompts = [cases[j] for j in data["pairs"][i]]
            def one(mark):
                return measure(engine, drafts, name, prompts, data["cap"], eos, mark=mark)

            if name == "transformers/batch":
                record = group_record(data, key, *one(None))
            else:
                result, observed = trace(key, one)
                record = group_record(data, key, *result)
                record["observed"] = observed
            append(stream, record)
            if offset+1 == len(ARMS):
                print("COMPLETED GROUP", rep, i, flush=True)
    info["peak_allocated"] = torch.cuda.max_memory_allocated()
    finish(dest, info, checks)
