"""Compare two Qwen verification schedules while Golem uses the same DSpine draft."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import torch

from ..candidate_retention import sha_file, write_json
from . import tile_graph
from .artifacts import GPUS, TARGET, device_info, digest, read, source, target_model
from .golem_joint import DEVICES, PROFILE
from .golem_study import ReplayClock, components, read_rows
from .math_panel import CAP, grade, verified
from .native_panel import finish, question_block, requests, validate_ids
from .packet_decode import generate, measure, proposal
from .packet_joint import relocate, unpack
from .packet_layout import CAPACITY
from .packet_records import duration, paths
from .paired_decode import start
from .pilot import append
from .tile_pairs import schedule, summarize

ARMS = tile_graph.VARIANTS
LAYOUT = tile_graph.TREE
REPEATS = 2
PROBES = 8
INNER = 4


def register(args, graph=tile_graph):
    if args.count not in (4, 24) or args.gpu not in DEVICES:
        raise ValueError("Use the pilot or development quartets on an A6000, L40 or L40S")
    data = requests(args.root, args.study, args.count, PROFILE, mirrored=True)
    indices = range(4) if args.count == 4 else range(8, 32)
    if (data["labels"] != list(map(str, indices)) or data["cap"] != CAP
            or len({tuple(x) for x in data["inputs"]}) != args.count
            or max(map(len, data["inputs"] + data["warm"])) + CAP + 63 > CAPACITY):
        raise ValueError("Changed panel order, response limit or cache capacity")
    data.pop("mirrored")
    data.update(program=graph.PROGRAM, methods=list(graph.VARIANTS),
                layouts={k: list(LAYOUT) for k in graph.VARIANTS},
                repeats=REPEATS, probes=PROBES, inner=INNER)
    if graph.COMPONENTS:
        data["component_clocks"] = True
        data["pilot_lockstep"] = args.count == 4
    return data


def replay_ms(engine, blocks):
    """Use the loaded graph buffers and exclude host copies, draft and argmax."""
    key = engine.key(blocks, len(engine.banks), engine.row_limit)
    graph = engine.graphs[key][0]
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    graph.replay()
    begin.record()
    for _ in range(INNER):
        graph.replay()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) / INNER


def probe_order(group, live, arms=ARMS):
    for _, _, order in schedule(1, PROBES, arms=arms):
        yield order if (group+live) % 2 else order[::-1]


def owners(group, live):
    """Rotate the selected prompt lengths across quartets and keep the slot order."""
    return sorted((group+i) % 4 for i in range(live))


def snapshot(engine, blocks):
    """Copy graph outputs before the next replay can overwrite shared buffers."""
    banks = [engine.banks[b.owner].storage for b in blocks]
    for bank, b in zip(banks, blocks, strict=True):
        bank.index_fill_(-2, b.slots, float("nan"))
    outputs = engine.verify(blocks)
    tensors = []
    for bank, b, out in zip(banks, blocks, outputs, strict=True):
        tensors.extend((torch.stack(out.hidden_states), out.logits.clone(), out.logits.argmax(-1),
                        bank.index_select(-2, b.slots)))
    return tensors


def probe(group, engines, prompts, drafts, cap, eos):
    """Hold the first real proposal trees fixed while varying active owners."""
    arms = tuple(engines)
    base = engines["baseline"]
    active = [start(base, i, prompt, drafts[i], cap, eos) for i, prompt in enumerate(prompts)]
    if not all(q.active(cap, eos) for q in active):
        raise ValueError("The first verification needs four live development requests")
    items = [proposal(base, q, *LAYOUT) for q in active]
    trees = [[b.tokens[0].tolist(), parent[0].tolist()] for b, parent in items]
    samples = []
    for live in range(1, 5):
        selected = owners(group, live)
        blocks = [items[i][0] for i in selected]
        left, right = (snapshot(engines[name], blocks) for name in arms)
        if any(not torch.equal(a.view(torch.uint8), b.view(torch.uint8)) or not torch.isfinite(a).all()
               for a, b in zip(left, right, strict=True)):
            raise ArithmeticError("First-tree hidden states, logits, tokens or cache writes changed")
        del left, right
        for order in probe_order(group, live, arms):
            ms = [replay_ms(engines[name], blocks) for name in order]
            samples.append(dict(owners=selected, order=list(order), ms=ms))
    return dict(group=group, trees=digest(trees), samples=samples)


def trials(data):
    for rep, group, order in schedule(data["count"]//4, REPEATS, arms=tuple(data["methods"])):
        indices = list(range(4*group, 4*group+4))
        for name in order:
            yield dict(repeat=rep, group=group, method=name, indices=indices,
                       prompts=digest([data["inputs"][i] for i in indices]))


def evaluate(folder, engines, data, prompts, drafts):
    if list(engines) != data["methods"]:
        raise ValueError("Expected both registered verifiers in order")
    cap, eos = data["cap"], set(data["eos"])
    with (folder/"probes.jsonl").open("x") as stream:
        for g in range(data["count"]//4):
            append(stream, probe(g, engines, prompts[4*g:4*g+4], drafts, cap, eos))
    truth = []
    for prompt in prompts:
        ((ids, _),), _ = generate(engines["baseline"], [prompt], [None], (1, False), cap, eos, audit=True)
        truth.append(ids)
    write_json(folder/"serial.json", truth)
    with (folder/"timing.jsonl").open("x") as stream:
        for key in trials(data):
            inputs = [prompts[i] for i in key["indices"]]
            result = measure(engines[key["method"]], inputs, drafts, LAYOUT, cap, eos)
            if result["ids"] != [truth[i] for i in key["indices"]]:
                raise ArithmeticError("Timed tokens differ from serial Qwen")
            append(stream, dict(key, **result))
            print("TIMED", key["repeat"], key["group"], key["method"], result["seconds"], flush=True)
    # Each arm replays all trees once after the uninstrumented timing passes.
    with (folder/"paths.jsonl").open("x") as stream:
        for name in data["methods"]:
            for i in range(0, len(prompts), 4):
                clock = ReplayClock() if data.get("component_clocks") else None
                batch, _ = generate(engines[name], prompts[i:i+4], drafts, LAYOUT, cap, eos,
                                    audit=True, observe=clock)
                if clock is None:
                    for j, (ids, events) in enumerate(batch):
                        append(stream, dict(method=name, index=i+j, ids=ids, events=events))
                else:
                    append(stream, dict(method=name, indices=list(range(i, i+4)),
                                        ids=[x for x, _ in batch], events=[e for _, e in batch],
                                        intervals=clock.intervals()))


def probe_results(records, audits, count, arms=ARMS):
    pairs = {n: [] for n in range(1, 5)}
    for group, row in zip(range(count//4), records, strict=True):
        quartet = audits[4*group:4*group+4]
        trees = [[[r["ids"][0], *r["events"][0][4]], r["events"][0][6]] for r in quartet]
        if row["group"] != group or row["trees"] != digest(trees) or len(row["samples"]) != 4*PROBES:
            raise ValueError("Changed development group, probe trees or sample count")
        for live in pairs:
            totals = {name: [] for name in arms}
            sample = row["samples"][(live-1)*PROBES:live*PROBES]
            for item, order in zip(sample, probe_order(group, live, arms), strict=True):
                if (item["owners"] != owners(group, live) or item["order"] != list(order)
                        or not all(map(duration, item["ms"]))):
                    raise ValueError("Changed active owners, crossover order or CUDA timing")
                for name, ms in zip(order, item["ms"], strict=True):
                    totals[name].append(ms)
            pairs[live].append([math.fsum(totals[name])/PROBES for name in arms])
    return [dict(live=n, rows=32*n, **summarize(values, arms=arms)) for n, values in pairs.items()]


def reconcile(data, rows, truth, audits, probes, grades):
    count, arms = data["count"], tuple(data["methods"])
    if len(truth) != count or len(grades) != count:
        raise ValueError("Expected one serial answer and one grade per prompt")
    for ids in truth:
        validate_ids(ids, data["cap"], data["eos"])
    times = [{name: [] for name in arms} for _ in range(count//4)]
    traces = {}
    for key, row in zip(trials(data), rows, strict=True):
        if (digest({k: row[k] for k in key}) != digest(key) or not duration(row["seconds"])
                or row["first"] != sorted(row["first"]) or type(row["calls"]) is not int
                or row["calls"] != max(map(len, row["steps"]))):
            raise ValueError("Changed trial order, prompt, time or verification count")
        name = key["method"]
        times[key["group"]][name].append(row["seconds"])
        for i, ids, first, ready, steps in zip(key["indices"], row["ids"], row["first"],
                                               row["ready"], row["steps"], strict=True):
            validate_ids(ids, data["cap"], data["eos"])
            if not duration(first) or not duration(ready) or not first <= ready <= row["seconds"]:
                raise ValueError("Invalid host clock")
            if any(len(s) != 4 or s[0] != 31 or any(type(x) is not int for x in s) for s in steps):
                raise ValueError("Expected a 31-position draft")
            if ids != truth[i] or traces.setdefault((name, i), steps) != steps:
                raise ArithmeticError("Generated tokens or accepted advances changed")
    extra = {}
    if data.get("component_clocks"):
        if any(len(row["indices"]) != 4 for row in audits):
            raise ValueError("Expected one replay clock per quartet")
        extra["components"] = components(audits)
        audits = [dict(method=r["method"], index=i, ids=ids, events=events)
                  for r in audits for i, ids, events in zip(r["indices"], r["ids"], r["events"], strict=True)]
    paths(data, audits, truth, traces)
    for a, b in zip(audits[:count], audits[count:], strict=True):
        if digest(a["events"]) != digest(b["events"]):
            raise ArithmeticError("Verifier changed a draft tree, verifier decision or advance")
    verifier = probe_results(probes, audits, count, arms)
    paired = summarize([[1000*math.fsum(g[name])/REPEATS for name in arms] for g in times], arms=arms)
    tokens, correct = REPEATS*sum(map(len, truth)), REPEATS*grades.count("correct")
    totals = []
    for name in arms:
        seconds = math.fsum(t for g in times for t in g[name])
        live_calls = [0]*4
        for row in rows:
            if row["method"] == name:
                lengths = list(map(len, row["steps"]))
                for j in range(row["calls"]):
                    live_calls[sum(n > j for n in lengths)-1] += 1
        totals.append(dict(method=name, requests=count*REPEATS, tokens=tokens, correct=correct,
                           calls_by_live={str(n): calls for n, calls in enumerate(live_calls, 1)},
                           seconds=seconds, tokens_s=tokens/seconds, gpu_s_correct=seconds/correct if correct else None))
    return dict(grades=grades, totals=totals, end_to_end=paired, verifier=verifier, **extra)


def score(args, data, rows):
    from transformers import AutoTokenizer
    folder = args.out
    truth = read(folder/"serial.json")
    tok = AutoTokenizer.from_pretrained(data["paths"]["target"], local_files_only=True, trust_remote_code=False)
    items = question_block(verified(args.root, tok, args.study), data["count"])
    grades = [grade(tok, ids, data["eos"], item.gold, data["cap"]) for item, ids in zip(items, truth, strict=True)]
    audits = read_rows(folder/"paths.jsonl")
    stats = reconcile(data, rows, truth, audits, read_rows(folder/"probes.jsonl"), grades)
    files = {name: sha_file(folder/name) for name in ("serial.json", "probes.jsonl", "paths.jsonl")}
    if data.get("pilot_lockstep"):
        from .private_lockstep import validate
        receipt = read(folder/"lockstep.json")
        validate(data["inputs"], audits[0], receipt)
        stats["lockstep_rounds"] = len(receipt["rounds"])
        files["lockstep.json"] = sha_file(folder/"lockstep.json")
    return dict(files=files, **stats)


@torch.inference_mode()
def run(args, data, graph=tile_graph):
    source(args.root)
    info = device_info(args.gpu)
    info.update(method=data["program"], requests=digest(data), begin_ns=time.monotonic_ns())
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out/"requests.json", data)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    warm = [torch.tensor([x], device="cuda") for x in data["warm"]]
    warm += [torch.cat([a, b], 1) for a, b in (warm, warm[::-1])]
    prompts = [torch.tensor([x], device="cuda") for x in data["inputs"]]
    net = target_model(data["paths"]["target"], disable_mmap=True)
    engines, drafts, checks = graph.prepare(args.root, data, net, warm, set(data["eos"]))
    graph.validate(checks)
    print("QUALIFIED", digest(checks), flush=True)
    info.update(setup_peak=torch.cuda.max_memory_allocated())
    torch.cuda.reset_peak_memory_stats()
    evaluate(args.out, engines, data, prompts, drafts)
    info.update(peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
    if data.get("pilot_lockstep"):
        torch.cuda.reset_peak_memory_stats()
        from .private_lockstep import check
        audit = read_rows(args.out/"paths.jsonl")[0]
        receipt = check(engines, prompts, drafts, data["cap"], set(data["eos"]), audit)
        write_json(args.out/"lockstep.json", receipt)
        info.update(lockstep_peak_bytes=torch.cuda.max_memory_allocated())
    result = score(args, data, read_rows(args.out/"timing.jsonl"))
    finish(args.out, info, dict(qualification=checks, results=result))


def verify(args, data, graph=tile_graph):
    original = read(args.out/"requests.json")
    info, rows, checks = unpack(args.out, digest(original))
    if (digest(relocate(data, original["paths"]["target"])) != digest(original)
            or info["release"] != args.out.parent.name or info["target"] != TARGET
            or info["gpu"] != GPUS[args.gpu] or info["method"] != data["program"]
            or not all(info[k] for k in ("uuid", "slurm", "host", "driver"))
            or not 0 < info["begin_ns"] < info["end_ns"]):
        raise ValueError("Changed experiment, device, release or checkpoint")
    graph.validate(checks["qualification"])
    result = score(args, data, rows)
    if digest(result) != digest(checks["results"]):
        raise ArithmeticError("Reconstructed results differ from the timing receipt")
    print("VERIFIED", info["slurm"], result, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("measure", "verify"))
    for name in ("root", "study", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--gpu", choices=DEVICES, required=True)
    parser.add_argument("--count", type=int, choices=(4, 24), required=True)
    args = parser.parse_args()
    data = register(args)
    if args.action == "measure":
        run(args, data)
    verify(args, data)


if __name__ == "__main__":
    main()
