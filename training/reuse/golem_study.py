"""Compare separate and grouped 31-position drafts on the same Qwen verifier."""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import re
import time

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import digest, source, target_model
from .draft_replay import subsets
from .golem_batch import BatchedDraft
from .graphdraft import GraphTree
from .group_graph import same
from .native_panel import begin, finish
from .packet_checks import LENGTHS, PRODUCTS, challenges, products, validate as check_groups
from .packet_decode import generate, measure
from .packet_layout import CAPACITY, shapes
from .packet_records import record, sequence
from .packet_system import DEEP, SERIAL
from .paired_parity import repeat
from .paired_qwen import PairedQwen
from .pilot import append
from .rivals import load_rival

BASE = "dspine/"+DEEP
BATCHED = "dspine/batched-31"
METHODS = {SERIAL: (1, False), BASE: (32, True), BATCHED: (32, True)}
LAYOUTS = tuple(dict.fromkeys(METHODS.values()))
WEIGHTS = ((4096, 4096), (1024, 4096), (12288, 4096), (4096, 12288), (151936, 4096))


def replay_checked(group, key, lengths):
    """Poison all active writes so a missing graph update cannot reuse the eager result."""
    banks = [[t for pair in d.bank for t in pair] for d in group.states]
    untouched = {i: torch.stack(bank) for i, bank in enumerate(banks) if i not in key}
    eager = group.forward(group.replicas(key))
    expected = {}
    for i in key:
        start = lengths[i]
        writes = [t[:, :, start-32:start+32] for t in banks[i]]
        expected[i] = torch.stack(writes)
        for tensor in writes:
            tensor.fill_(float("nan"))
    captured = group.replay(key)
    for i, reference in expected.items():
        start = lengths[i]
        actual = torch.stack([t[:, :, start-32:start+32] for t in banks[i]])
        if not torch.equal(reference, actual) or not torch.isfinite(actual).all():
            raise ArithmeticError("Batched draft replay changed or skipped a cache write")
    if any(not torch.equal(torch.stack(banks[i]), ref) for i, ref in untouched.items()):
        raise ArithmeticError("Batched draft changed an inactive cache")
    return eager, captured


def draft_checks(engine, group, warm):
    """Exercise all subsets at distinct prefix lengths, including the last legal cursor."""
    references = []
    for d, bank, n, prompt in zip(group.states, engine.banks, LENGTHS, warm, strict=True):
        tokens = repeat(prompt, n+1)
        pos = bank.all_pos[None]
        prefill = bank(tokens[:, :n], pos[:, :n], bank.make_cache(), True, True, logits_to_keep=1)
        tokens[:, n] = prefill.logits[:, -1].argmax(-1)
        d.begin(tokens, prefill, pos, n)
        proposal, _ = d.propose(tokens, n)
        references.append((proposal.ids, d.refiner.tree))
    records = []
    for key in subsets():
        eager, captured = replay_checked(group, key, LENGTHS)
        for i, direct, replayed in zip(key, eager, captured, strict=True):
            original = same(references[i], replayed)
            if not same(direct, replayed) or len(key) == 1 and not original:
                raise ArithmeticError("Draft capture changed the tree or the singleton control")
            records.append(dict(owners=list(key), owner=i, prefix=LENGTHS[i], cache_checked=True,
                                same_original=original))
    return records


def warmup(engine, drafts, warm, eos, group, *, methods=METHODS, grouped_method=BATCHED):
    """Check the complete visible response on each of four singletons and one quartet."""
    hashes = {}
    for name, layout in methods.items():
        batched = group if name == grouped_method else None
        batch, _ = generate(engine, warm, drafts[name], layout, 64, eos, audit=True, group=batched)
        single = []
        for prompt in warm:
            (item,), _ = generate(engine, [prompt], drafts[name][:1], layout, 64, eos,
                                  audit=True, group=batched)
            single.append(item)
        if name != grouped_method and single != batch:
            raise ArithmeticError("The control changed its path across loads")
        if [ids for ids, _ in batch] != [ids for ids, _ in single]:
            raise ArithmeticError("Warmup produced different tokens across loads")
        hashes[name] = dict(ids=digest([ids for ids, _ in batch]), single=digest(single), batch=digest(batch))
    return hashes


def validate_verifier(checks):
    check_groups(checks["groups"], LAYOUTS)
    projections = [[k, size, *weight] for k, weight in zip(PRODUCTS, WEIGHTS, strict=True)
                   for size in (65, 96, 128)]
    if checks["products"] != projections:
        raise ValueError("Incomplete Qwen projection checks")


def validate_checks(checks):
    validate_verifier(checks)
    expected = [(list(key), i, LENGTHS[i]) for key in subsets() for i in key]
    draft = checks["draft"]
    warm = checks["warm"]
    if ([(r["owners"], r["owner"], r["prefix"]) for r in draft] != expected
            or any(r["cache_checked"] is not True or type(r["same_original"]) is not bool
                   or len(r["owners"]) == 1 and not r["same_original"]
                   for r in draft)
            or set(warm) != set(METHODS)
            or any(not re.fullmatch("[0-9a-f]{64}", w[k]) for w in warm.values() for k in ("ids", "single", "batch"))
            or len({w["ids"] for w in warm.values()}) != 1
            or warm[BASE]["single"] != warm[BATCHED]["single"]
            or any(warm[m]["single"] != warm[m]["batch"] for m in (SERIAL, BASE))):
        raise ValueError("Incomplete GPU qualification or changed warmup response")


def prepare_verifier(data, warm):
    net = target_model(data["paths"]["target"], disable_mmap=True)
    engine = PairedQwen(net, CAPACITY, fixed=True, owners=4, row_limit=128)
    for bank in engine.banks:
        bank.uniform_norm = bank.uniform_silu = True
    for layout in LAYOUTS:
        for blocks in shapes(engine, *layout):
            engine.capture(blocks)
    checks = dict(products=products(engine), groups=challenges(engine, warm, LAYOUTS))
    return engine, checks


def prepare(root, data, warm, eos):
    engine, checks = prepare_verifier(data, warm)
    net = engine.target
    parts, revision = load_rival(root, "dspine", net)
    if revision != Path(data["paths"]["dspine"]).name:
        raise ValueError("Changed DSpine revision")
    states = [GraphTree(parts, "dspine", DEEP, net, CAPACITY) for _ in warm]
    for d in states:
        d.capture()
    group = BatchedDraft(states)
    group.capture()
    drafts = {SERIAL: [None]*4, BASE: states, BATCHED: states}
    checks.update(draft=draft_checks(engine, group, warm), warm=warmup(engine, drafts, warm, eos, group))
    validate_checks(checks)
    print("QUALIFIED", len(engine.graphs), len(group.graphs), digest(checks), flush=True)
    return engine, drafts, group, checks


class ReplayClock:
    """Record CUDA stream intervals only on the separate path reconstruction pass."""

    def __init__(self):
        self.points = []

    def __call__(self, label, live):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.points.append((label, live, event, time.perf_counter_ns(), time.thread_time_ns()))

    def intervals(self):
        self.points[-1][2].synchronize()
        return [[label, live, start.elapsed_time(end), (t1-t0)*1e-6, (cpu1-cpu0)*1e-6]
                for (_, _, start, t0, cpu0), (label, live, end, t1, cpu1) in zip(self.points, self.points[1:])]


def components(audits):
    """Keep the tail with fewer active owners separate from the full quartet."""
    times = defaultdict(list)
    for row in audits:
        n = len(row["indices"])
        steps = list(map(len, row["events"]))
        expected = [("prefill", n)]
        for j in range(max(steps)):
            live = sum(k > j for k in steps)
            expected.extend((label, live) for label in ("proposal", "verifier", "readback", "commit"))
        intervals = row["intervals"]
        if [(k, live) for k, live, *_ in intervals] != expected:
            raise ValueError("Replay intervals differ from the live request counts")
        for k, live, stream, host, cpu in intervals:
            for clock, ms in (("cuda_stream", stream), ("host_wall", host), ("host_thread", cpu)):
                if type(ms) not in (float, int) or not 0 <= ms < math.inf:
                    raise ValueError("Invalid replay clock interval")
                times[row["method"], n, k, live, clock].append(ms)
    return [dict(method=m, concurrency=n, component=k, live=live, clock=clock, intervals=len(xs),
                 total_ms=math.fsum(xs), mean_ms=math.fsum(xs)/len(xs))
            for (m, n, k, live, clock), xs in sorted(times.items())]


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def reconcile(folder, data, rows):
    from .golem_records import verify
    path = folder/"paths.jsonl"
    audits = read_rows(path)
    stats = verify(data, rows, audits, SERIAL, BASE, BATCHED)
    return dict(paths=sha_file(path), stats=stats, components=components(audits))


def validate(folder, data, rows, checks):
    validate_checks(checks)
    result = reconcile(folder, data, rows)
    if any(digest(checks[k]) != digest(v) for k, v in result.items()):
        raise ArithmeticError("Reconstructed paths, acceptance or component costs changed")


def evaluate(folder, engine, data, prompts, drafts, eos, group, *, methods=METHODS, grouped_method=BATCHED,
             routes=None):
    answers = {}
    for audit, path in ((False, "timing.jsonl"), (True, "paths.jsonl")):
        with (folder/path).open("x") as stream:
            for key in sequence(data["labels"], data["methods"]):
                rep, _, indices, name = key
                if audit and rep:
                    break
                inputs = [prompts[i] for i in indices]
                if routes is None:
                    verifier, batched = engine, group if name == grouped_method else None
                else:
                    verifier, batched = routes[name]
                args = (verifier, inputs, drafts[name][:len(inputs)], methods[name], data["cap"], eos)
                if audit:
                    observe = ReplayClock()
                    batch, _ = generate(*args, audit=True, group=batched, observe=observe)
                    row = dict(method=name, indices=indices, ids=[x for x, _ in batch],
                               events=[e for _, e in batch], intervals=observe.intervals())
                else:
                    row = record(data, key, measure(*args, group=batched))
                append(stream, row)
                for i, ids in zip(indices, row["ids"], strict=True):
                    if answers.setdefault(i, ids) != ids:
                        raise ArithmeticError(f"Generated tokens diverged on prompt {i} for {name}")
                if len(indices) == 4:
                    print(path, rep, name, indices, row.get("seconds"), flush=True)


@torch.inference_mode()
def run(args, data):
    source(args.root)
    plan, folder, info = begin(args, "controlled")
    if (plan != data or data["methods"] != list(METHODS)
            or data["layouts"] != {k: list(v) for k, v in METHODS.items()}
            or max(map(len, data["inputs"]+data["warm"])) + data["cap"] + 63 > CAPACITY):
        raise ValueError("Changed Golem methods or prompt limits")
    write_json(folder/"requests.json", data)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    eos = set(data["eos"])
    warm = [torch.tensor([x], device="cuda") for x in data["warm"]]
    warm += [torch.cat([a, b], 1) for a, b in (warm, warm[::-1])]
    prompts = [torch.tensor([x], device="cuda") for x in data["inputs"]]
    engine, drafts, group, checks = prepare(args.root, data, warm, eos)
    info.update(setup_peak=torch.cuda.max_memory_allocated())
    torch.cuda.reset_peak_memory_stats()
    evaluate(folder, engine, data, prompts, drafts, eos, group)
    info.update(evaluation_peak=torch.cuda.max_memory_allocated())
    checks.update(reconcile(folder, data, read_rows(folder/"timing.jsonl")))
    finish(folder, info, checks)
