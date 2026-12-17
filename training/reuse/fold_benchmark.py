"""Separate isolated vocabulary timing from interleaved complete Compact requests."""
from __future__ import annotations

import math
import re
import time

import torch

from .compact import Config
from .fold_probe import compare
from .folded import Folded
from .history_benchmark import explicit, methods_for

CHAIN = "graph-7"
TREE = "graph-tree-best-d7-w31-flex-shared"
ORIGINAL = ("native", "fresh", CHAIN, TREE)
PAIRS = 8
REPLAYS = 16


def methods():
    return ([("compact", p) for p in ORIGINAL] +
            [("compact-folded", p) for p in (CHAIN, TREE)])


def isolated(draft, folded, x):
    """Time the two readouts on identical inputs. Alternate which graph goes first."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    elapsed = {"direct": [], "folded": []}
    with torch.cuda.stream(stream):
        def original():
            return draft.head(draft.model.final(draft.model.project(x)))

        ops = {"direct": original, "folded": lambda: folded(x)}
        graphs, outputs = {}, {}
        for name, run in ops.items():
            for _ in range(3):
                run()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                outputs[name] = run()
            graphs[name] = graph
            graph.replay()
            if not torch.equal(outputs[name], run()):
                raise ValueError("Captured projection diverged from eager evaluation")
        for repeat in range(PAIRS):
            for name in (list(ops) if repeat % 2 == 0 else list(reversed(ops))):
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
                for _ in range(REPLAYS):
                    graphs[name].replay()
                end.record()
                end.synchronize()
                elapsed[name].append(begin.elapsed_time(end)/REPLAYS)
    torch.cuda.current_stream().wait_stream(stream)
    return elapsed


def prepare(model, target, net, warm, *, capture):
    if capture:
        torch.cuda.synchronize()
    start = time.perf_counter()
    folded = Folded(model, target.get_output_embeddings())
    if capture:
        torch.cuda.synchronize()
    prep = time.perf_counter()-start
    runners = methods_for(model, target, net, capture=capture, policies=ORIGINAL)
    group = methods_for(model, target, net, capture=False, policies=(CHAIN, TREE))
    for (_, policy), (engine, draft) in group.items():
        draft.readout = folded
        if capture:
            draft.capture()
        runners["compact-folded", policy] = engine, draft
    if list(runners) != methods() or any(d.model is not model for _, d in runners.values()):
        raise ValueError("Unpaired Compact methods")
    samples = []
    for _, prompt in warm:
        n = prompt.size(1)
        pos = target.all_pos[None]
        out = target(prompt, pos[:, :n], target.make_cache(), True, True, logits_to_keep=1)
        tokens = torch.cat([prompt, out.logits[:, -1].argmax(-1, keepdim=True)], 1)
        recorded = {}
        for key, p in methods():
            if p not in (CHAIN, TREE):
                continue
            engine, draft = runners[key, p]
            if engine is not target:
                raise ValueError("Folded and direct methods must use one verifier")
            draft.begin(tokens, out, pos, n)
            block, _ = draft.propose(tokens, n)
            recorded[key, p] = (block.ids[0].tolist() if p == CHAIN
                                else explicit(block.ids, draft.refiner.tree))
        base = runners["compact", CHAIN][1]
        memory = model.memory(base.views)
        embedding = base.embed(base.anchor)
        stats, direct, changed = compare(base, folded, memory, base.length, embedding, base.anchor)
        for label, (seq, tree) in (("compact", direct), ("compact-folded", changed)):
            if recorded[label, CHAIN] != seq or recorded[label, TREE] != tree:
                raise ValueError("Captured chain or tree differs from its own eager reference")
        if capture:
            x, _, _, _ = model.mix(memory, base.length, embedding)
            stats["isolated_ms"] = isolated(base, folded, x)
        samples.append(stats)
    return runners, dict(samples=samples, prep_seconds=prep, folded_bytes=folded.nbytes)


def validate_checks(report, c=Config(), *, itemsize=2):
    if (report["folded_bytes"] != c.vocab*c.width*itemsize or len(report["samples"]) != 2
            or not 0 < report["prep_seconds"] < math.inf):
        raise ValueError("Missing setup measurements or incorrect readout size")
    for s in report["samples"]:
        times = s["isolated_ms"]
        if (not 0 <= s["mean_error"] <= s["max_error"] < math.inf
                or not 0 <= s["common_paths"] <= 31 or not 0 <= s["slots_same"] <= 7
                or s["first_same"] not in (0, 1)
                or s["chain_same"] != int(s["slots_same"] == 7)
                or s["first_same"] > s["slots_same"] or s["first_same"] < s["chain_same"]
                or set(times) != {"direct", "folded"}
                or any(len(v) != PAIRS or not all(0 < t < math.inf for t in v) for v in times.values())):
            raise ValueError("Invalid projection comparison")


def validate_records(records, count):
    """Require identical controlled answers and repeatable paths within a method."""
    for i in range(count):
        reference = records["target/serial"][0, i]["ids"]
        for repeat in (0, 1):
            if records["target/serial"][repeat, i]["ids"] != reference:
                raise ValueError("Serial reference changed")
            for key, p in methods():
                if p == "native":
                    continue
                both = records[key+"/"+p]
                result = both[repeat, i]
                if (result["ids"] != reference or not re.fullmatch("[0-9a-f]{64}", result.get("trace", ""))
                        or any(result[k] != both[0, i][k] for k in ("trace", "rounds", "accepted"))):
                    raise ValueError("Controlled answer or repeated draft path changed")
            fresh, graph = (records["compact/"+p][repeat, i] for p in ("fresh", CHAIN))
            if any(fresh[k] != graph[k] for k in ("trace", "rounds", "accepted")):
                raise ValueError("Original eager and captured chains differ")
