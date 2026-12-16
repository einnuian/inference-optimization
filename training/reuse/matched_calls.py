"""Replay the six local seven-token chains on the same recorded math answers.

The first pass follows each chain's actual committed prefixes. The second
visits a fixed set of every sixteenth prefix, independently of all models.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import digest, source, target_model
from .compact_graph import CapturedCompact
from .cpu_quality import FROZEN
from .full_grid import SHARDS, committed, streams
from .graphdraft import GraphDraft
from .math_panel import CAPACITY
from .pilot import append
from .quality_cases import study
from .verified_arms import LOCAL, MATCH, students

STEP = 16
PROTOCOL = "local-chain-v1"


def trace(draft, hidden, prompt, answer, *, fixed):
    """The proposal receives exactly the committed history through its anchor."""
    n, end = len(prompt), len(answer)-1
    if not n or end < 1 or any(x.shape[:2] != (1, n+end) for x in hidden.values()):
        raise ValueError("Incomplete Qwen history")
    def block(lo, hi):
        return SimpleNamespace(hidden_states={k: x[:, lo:hi] for k, x in hidden.items()})
    cursor = 0
    records = []
    for _ in range(end):
        previous = n+cursor
        tokens = torch.tensor([prompt+answer[:cursor+1]])
        if not cursor:
            draft.begin(tokens, block(0, n), None, n)
        else:
            draft.collect(block(last, previous), previous-last)
        proposal, reused = draft.propose(tokens, previous)
        if (proposal.ids.shape != (1, 7) or reused or proposal.ids.dtype != torch.long
                or (proposal.ids < 0).any() or (proposal.ids >= 151936).any()):
            raise ValueError("Expected seven newly computed tokens")
        guesses = proposal.ids[0].tolist()
        truth = answer[cursor+1:cursor+8]
        hits = 0
        for predicted, actual in zip(guesses, truth):
            if predicted != actual:
                break
            hits += 1
        jump = min(hits+1, end-cursor)
        records.append(dict(start=cursor, guesses=guesses, available=len(truth), hits=hits, advance=jump))
        last = previous
        cursor += STEP if fixed else jump
        if cursor >= end:
            break
    return records


def audit(records, answer, *, fixed):
    """Independently reconstruct the verified progress and all threshold counts."""
    end = len(answer)-1
    cursor = 0
    tally = Counter()
    for r in records:
        if cursor >= end or r["start"] != cursor or len(r["guesses"]) != 7:
            raise ValueError("A prefix is missing or repeated")
        target = answer[cursor+1:cursor+8]
        width = len(target)
        agreements = [r["guesses"][:i] == target[:i] for i in range(1, width+1)]
        n = sum(agreements)
        advance = min(n+1, end-cursor)
        if (r["hits"], r["available"], r["advance"]) != (n, width, advance):
            raise ValueError("The advance disagrees with the recorded answer")
        for k in range(1, 8):
            tally[f"matched{k}"] += int(n >= k)
            tally[f"eligible{k}"] += int(width >= k)
        tally.update(rounds=1, hits=n, extendible=int(n == 7 and end-cursor > 8),
                     advance=advance, available=width, corrected=int(n < advance))
        cursor += STEP if fixed else advance
    if not end or cursor < end or (not fixed and tally["advance"] != end):
        raise ValueError("Truncated response")
    return dict(tally)


def runners(models, net):
    if set(models) != set(MATCH):
        raise ValueError("Missing a reference model or matched checkpoint")
    methods, layers = {}, set()
    for k, m in models.items():
        if k in LOCAL:
            methods[k] = GraphDraft(m, LOCAL[k], "graph-7", net, capacity=CAPACITY)
        else:
            methods[k] = CapturedCompact(m, net, "graph-7")
            layers.update(m.c.taps)
    return methods, sorted(layers)


@torch.inference_mode()
def run(args):
    source(args.root)
    torch.manual_seed(42)
    data = study(args)
    pairs = streams(data)
    net = target_model(data["paths"]["target"], device="cpu", disable_mmap=True)
    hashes, models = students(args, "p1", load=True, device="cpu")
    methods, layers = runners(models, net)
    refs = {k: methods[k] for k in LOCAL}
    signature = dict(study=FROZEN, release=os.environ["REUSE_COMMIT"], hashes=hashes, trial=PROTOCOL,
                     cpu=torch.backends.cpu.get_cpu_capability(), threads=torch.get_num_threads(),
                     torch=str(torch.__version__), stride=STEP)
    ids = list(range(args.shard, len(pairs), SHARDS))
    folder = args.out/f"part-{args.shard:02}"
    folder.mkdir(parents=True, exist_ok=True)
    log = folder/"chains.jsonl"
    done = [json.loads(s) for s in log.read_text().splitlines()] if log.exists() else []
    for i, row in zip(ids[:len(done)], done, strict=True):
        if (row["index"] != i or row["signature"] != signature
                or row["sha256"] != sha_file(folder/f"{i:02}.json")):
            raise ValueError("Cannot mix results across runs")
    print("BEGIN", ids, len(done), signature, flush=True)
    with log.open("a") as f:
        for i in ids[len(done):]:
            start = time.monotonic()
            prompt, answer = pairs[i]
            h, departures = committed(net, refs, layers, prompt, answer)
            if tuple(sorted(h)) != tuple(sorted({l+1 for d in refs.values()
                                                 for l in d.model.target_layer_ids} | {l+1 for l in layers})):
                raise ValueError("Missing or extra layers")
            details = {}
            totals = {}
            for name, draft in methods.items():
                details[name] = {}
                totals[name] = {}
                for key, fixed in (("route", False), ("common", True)):
                    result = trace(draft, h, prompt, answer, fixed=fixed)
                    details[name][key] = result
                    totals[name][key] = audit(result, answer, fixed=fixed)
                if details[name]["route"][0] != details[name]["common"][0]:
                    raise ValueError("The first proposal changed after a reset")
                print("CHAIN", i, name, totals[name]["route"]["rounds"], totals[name]["common"]["hits"],
                      round(time.monotonic()-start, 2), flush=True)
            path = folder/f"{i:02}.json"
            write_json(path, details)
            append(f, dict(index=i, signature=signature, prompt=digest(prompt), answer=digest(answer),
                           teacher=departures, length=len(answer), sha256=sha_file(path), totals=totals))
    write_json(folder/"complete.json", dict(indices=ids, signature=signature, sha256=sha_file(log)))


def main():
    p = argparse.ArgumentParser()
    for k in ("root", "reference", "study", "match", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
