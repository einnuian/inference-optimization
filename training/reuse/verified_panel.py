"""Time matched speculative-decoding experiments and keep their evidence private."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from . import history_benchmark as history
from . import rank31
from . import pool_gpu
from .artifacts import GPUS, digest, read, source, target_model
from .graphdraft import prepare
from .grouped_qwen import CacheQwen
from .joint import order_for
from .math_panel import CAP
from .native_panel import begin, finish, make_record, requests, schedule
from .order_check import test_attention
from .pilot import append, run_one
from .verified_arms import (COHORTS, LOCAL, SERIAL, grid_checks, names, spine_graphs, students)


def plan(args, design, count):
    if design in ("rank31", "pool31") and count != 24:
        raise ValueError("Use all 24 math questions for this comparison")
    if count not in (24, 30) or design not in COHORTS:
        raise ValueError("Use a registered development panel")
    native = design == "p2"
    profile = "dspine-depth" if native else "depth"
    data = requests(args.root, args.study, count, profile, mirrored=native)
    if not native and design != "rank31":
        del data["paths"]["dspine"]
    longest = max(map(len, data["warm"] + data["inputs"]))
    capacity = max(2304, ((longest + CAP + 32 + 63)//64)*64)
    if capacity > 8192:
        raise ValueError("Request exceeds native engine capacity")
    data.update(design=design, cap=CAP, capacity=capacity, arms=names(design),
                students=students(args, design)[0])
    if design == "updates":
        data["training"] = {
            key: dict(gpu=read(folder/"trained.json")["signature"]["gpu"],
                      receipt=sha_file(folder/"trained.json"))
            for key, folder in (("matched", args.match), ("control", args.control))}
    return data


def components(args, data, target, warm):
    from .rivals import load_rival
    methods = {SERIAL: None}
    design = data["design"]
    checks = {}
    if design in ("p2", "rank31"):
        parts, revision = load_rival(args.root, "dspine", target.original)
        if revision != Path(data["paths"]["dspine"]).name:
            raise ValueError("Different DSpine revision")
        ranking = design == "rank31"
        drafts = (rank31.drafts if ranking else spine_graphs)(parts, target)
        checks["grids"] = grid_checks(drafts, target, warm, ranking=ranking)
        methods.update({"dspine/"+p: g for p, g in drafts.items()})
    else:
        hashes, models = students(args, design, load=True)
        if hashes != data["students"]:
            raise ValueError("Loaded different student weights")
        for key, policies in COHORTS[design].items():
            model = models[key].cuda()
            if key in LOCAL:
                drafts = prepare(model, LOCAL[key], policies, target)
            elif design == "pool31":
                drafts = pool_gpu.drafts(model, target)
                checks["graphs"] = pool_gpu.checks(drafts, target, warm)
            else:
                group = history.methods_for(model, target, target.original, capture=True, policies=policies)
                rules = {p: history.RULES[p] for p in policies if p in history.RULES}
                checks[key] = history.checks(group, warm, rules)
                drafts = {p: draft for (_, p), (_, draft) in group.items()}
            methods.update({key+"/"+p: g for p, g in drafts.items()})
    if list(methods) != data["arms"]:
        raise ValueError("Changed treatment order")
    return methods, checks


def counters(events):
    return dict(accepted_past15=sum(max(0, e[1]-15) for e in events),
                rounds_past15=sum(e[1] > 15 for e in events),
                trace=digest([e[:4] for e in events]))


def branches(events):
    """Count verified choices of a later sibling, including terminal matches."""
    choices = rounds = extra = 0
    for k, hits, n, _, tokens, top, parents in events:
        if not len(tokens) == len(parents) == len(top)-1 == k or not hits <= n <= hits+1:
            raise ValueError("Invalid tree evidence")
        first, nodes = {}, {}
        for i, (p, t) in enumerate(zip(parents, tokens), 1):
            if not 0 <= p < i or (p, t) in nodes:
                raise ValueError("Invalid packed path")
            first.setdefault(p, i)
            nodes[p, t] = i
        parent, offset = 0, None
        for j in range(hits):
            child = nodes[parent, top[parent]]
            if child != first[parent]:
                choices += 1
                if offset is None:
                    offset = j
            parent = child
        if offset is not None:
            rounds += 1
            extra += hits-offset
    return dict(later_siblings=choices, rounds_with_alternative=rounds, matches_from_alternative=extra)


def runtime(net, capacity, design):
    target = CacheQwen(net, capacity=capacity, fixed=True, ordered=True)
    target.uniform_norm = target.uniform_silu = True
    target.capture({"p2": [1, 16, 24, 32], "rank31": [1, 16, 32]}.get(design, [1, 8]))
    target.capture_tree(k=31, shared=True)
    return target


def prompt_order(data, rep):
    indices = range(data["count"])
    for i in indices if rep == 0 else reversed(indices):
        for j, method in enumerate(order_for(data["arms"], data["labels"][i], rep)):
            yield i, j, method


def warmup(target, methods, warm, eos):
    results = {}
    for label, prompt in warm:
        expected = None
        records = {}
        for name, draft in methods.items():
            row = run_one(target, draft, name, prompt, 96, eos, audit=True)
            if expected is None:
                expected = row["ids"]
            if row["ids"] != expected:
                raise ValueError(f"Warmup tokens differ for {name}")
            records[name] = dict(ids=digest(row["ids"]), trace=digest(row["events"]))
        results[label] = records
    return results


@torch.inference_mode()
def controlled(args):
    data, dest, info = begin(args, "controlled")
    source(args.root)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    def tensors(rows):
        return [torch.tensor([ids], device="cuda", dtype=torch.long) for ids in rows]
    warm = list(enumerate(tensors(data["warm"])))
    cases = tensors(data["inputs"])
    eos = set(data["eos"])
    attention = test_attention(shared=True, rows=32, capacity=data["capacity"])
    print("ATTENTION CHECKED", len(attention), flush=True)
    net = target_model(data["paths"]["target"], disable_mmap=True)
    target = runtime(net, data["capacity"], data["design"])
    methods, checks = components(args, data, target, warm)
    checks.update(attention=attention, warm=warmup(target, methods, warm, eos))
    print("WARMED", data["arms"], torch.cuda.memory_allocated(), flush=True)
    with (dest/"timing.jsonl").open("x") as out:
        for rep in (0, 1):
            for i, j, name in prompt_order(data, rep):
                row = run_one(target, methods[name], name, cases[i], data["cap"], eos)
                rec = make_record(name, rep, i, j, row["seconds"], row["ids"], data,
                                  rounds=row["rounds"], accepted=row["accepted"], **counters(row["events"]))
                append(out, rec)
                if j+1 == len(methods):
                    print("MEASURED", rep, i, flush=True)
    info["timing_peak_bytes"] = torch.cuda.max_memory_allocated()
    # Collect full paths after the timed repeats. The scorer checks both
    # repetitions against this independent reconstruction of the same run.
    with (dest/"paths.jsonl").open("x") as audit:
        for i, prompt in enumerate(cases):
            for name, draft in methods.items():
                if not hasattr(draft, "generate_tree"):
                    continue
                row = run_one(target, draft, name, prompt, data["cap"], eos, audit=True)
                append(audit, dict(method=name, index=i, ids=row["ids"], events=row["events"]))
    checks["paths"] = sha_file(dest/"paths.jsonl")
    finish(dest, info, checks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "controlled", "engine", "score", "preflight"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--match", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--dense", type=Path)
    parser.add_argument("--design", choices=COHORTS)
    parser.add_argument("--profile", choices=("depth", "dspine-depth"))
    parser.add_argument("--count", type=int, choices=(24, 30))
    parser.add_argument("--phase", type=int, choices=(0, 1))
    parser.add_argument("--mirrored", action="store_true")
    parser.add_argument("--gpu", choices=GPUS)
    parser.add_argument("--method", choices=("sglang/target", "sglang/dspine"))
    args = parser.parse_args()
    if args.action == "prepare":
        data = plan(args, args.design, args.count)
        if data["profile"] != args.profile or bool(data.get("mirrored")) != args.mirrored:
            raise ValueError("Incorrect native process schedule")
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out/"requests.json", data)
        if args.mirrored:
            (args.out/"schedule.tsv").write_text("".join(
                f"{method}\t{rep if rep is not None else '-'}\n" for method, rep in schedule(args.profile)))
    elif args.action == "preflight":
        source(args.root)
        weights, _ = students(args, args.design, load=True, device="cpu")
        for count in ((24,) if args.design in ("rank31", "pool31") else (24, 30)):
            data = plan(args, args.design, count)
            if data["students"] != weights:
                raise ValueError("Student preflight mismatch")
            print("PREFLIGHT", args.design, count, data["capacity"], digest(data), weights)
    elif args.action == "controlled":
        controlled(args)
    elif args.action == "engine":
        from .native_engine import measure
        measure(args)
    else:
        from .verified_score import score
        score(args)


if __name__ == "__main__":
    main()
