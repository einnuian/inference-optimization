"""Replay our trained drafter on the same 64 prompts used for the released models."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from .artifacts import digest, read, snapshot, source, target_model
from .compact import CompactDraft
from .copy_tree import accepted, alternatives, paths
from .decode import generate
from .diagnostic import hit_length, read_compact
from .mtp_tree import propose
from .pilot import append
from .ranking_probe import CAP, Capture, walk
from .summarize import checked_lines
from .train import DATA_SHA
from .validation_sample import SIZE, sample

CHECKPOINT = "87869786cf4e64a16c2b1273569e0a519773601f8168e1198bf273b1836c484e"
POLICIES = ("chain", "recursive-15", "15-t1", "31-t1", "31-t2", "31-copy", "31-branch")
COMPARISONS = (("chain", "recursive-15"), ("recursive-15", "15-t1"), ("15-t1", "31-t1"),
               ("31-t1", "31-t2"), ("31-t1", "31-copy"), ("31-t1", "31-branch"), ("chain", "31-t1"))


def proposals(grid, committed):
    """Each position costs one verifier row, including copied tokens."""
    ranked = paths(grid, 31)
    variants = alternatives(ranked, committed)
    control = grid.tree(15)
    old = [()]
    for parent, token in zip(control.parent[0].tolist(), control.tokens(grid.candidates)[0].tolist()):
        old.append(old[parent]+(token,))
    return {"recursive-15": tuple(old[1:]), "15-t1": ranked[:15], "31-t1": ranked,
            "31-t2": paths(grid, 31, 2.), "31-copy": variants["suffix"], "31-branch": variants["branch"]}


def advance_by(chain, trees, truth):
    """A correction or bonus advances the cursor by one when the answer has room."""
    if not truth or len(chain) != 7 or set(trees) != set(POLICIES[1:]):
        raise ValueError("Missing reference or policy")
    matched = {"chain": hit_length(chain, truth[:7])}
    for key, nodes in trees.items():
        size = 15 if key in ("15-t1", "recursive-15") else 31
        if len(nodes) != size or len(set(nodes)) != size:
            raise ValueError("Candidate count changed")
        matched[key] = accepted(nodes, truth)
    return {k: min(v+1, len(truth)) for k, v in matched.items()}


def replay(draft, prompt, answer, hidden):
    """Use just the context preceding the anchor, as in ordinary Compact decoding."""
    n = len(prompt)
    tokens = torch.tensor([prompt+answer])
    def history(begin, end):
        return SimpleNamespace(hidden_states={i: x[:, begin:end] for i, x in hidden.items()})
    draft.begin(tokens[:, :n+1], history(0, n), None, n)
    def advance(offset):
        start = n+offset
        if offset:
            draft.collect(history(draft.committed, start), start-draft.committed)
        block, reused = draft.propose(tokens[:, :start+1], start)
        grid = propose(draft.markov_head, block.base, tokens[:, start], "recursive")
        if reused or not torch.equal(block.ids, grid.chain()):
            raise ValueError("The dense greedy chain changed")
        trees = proposals(grid, tokens[0, :start+1].tolist())
        return advance_by(block.ids[0].tolist(), trees, answer[offset+1:])
    return walk(len(answer), advance, policies=POLICIES, limit=8)


def check(cases, inputs):
    for row, prompt in zip(cases, inputs, strict=True):
        n = row["length"]
        if (row["prompt"] != prompt["prompt"] or not 1 <= n <= CAP or n < CAP and not row["stopped"]
                or set(row["paths"]) != set(POLICIES) or len(row["answer"]) != 64):
            raise ValueError("Invalid Compact trajectory")
        for values in row["paths"].values():
            if sum(values) != n-1 or any(type(x) is not int or not 1 <= x <= 8 for x in values):
                raise ValueError("Trajectory fails to consume the answer exactly once")


def summarize(cases, inputs):
    check(cases, inputs)
    if len(inputs) != SIZE or any(len({x[k] for x in inputs}) != SIZE for k in ("group", "prompt", "conversation")):
        raise ValueError("Require the 64 distinct groups")
    rng = np.random.default_rng(20261213)
    wt = rng.multinomial(SIZE, [1/SIZE]*SIZE, size=10000)
    count = {k: np.array([len(x["paths"][k]) for x in cases]) for k in POLICIES}
    deltas = []
    for base, method in COMPARISONS:
        control = count[base]
        change = count[method]-control
        denom = wt @ control
        if np.any(denom == 0):
            raise ValueError("Empty bootstrap comparison")
        low, high = np.quantile(-100*(wt @ change)/denom, [.025, .975])
        deltas.append(dict(control=base, method=method, fewer=int((change < 0).sum()),
                           more=int((change > 0).sum()), ties=int((change == 0).sum()),
                           low=float(low), high=float(high), saved_pct=float(-100*change.sum()/control.sum())))
    return dict(checks={k: int(v.sum()) for k, v in count.items()}, contrasts=deltas,
                tokens=sum(x["length"] for x in cases), capped=sum(not x["stopped"] for x in cases))


@torch.inference_mode()
def run(args):
    if torch.get_num_threads() != 16:
        raise ValueError("Use the same 16-thread configuration as the released models")
    args.out.mkdir(parents=True, exist_ok=False)
    source(args.root)
    torch.manual_seed(42)
    path = snapshot(args.root)
    name, model, h = read_compact(args.compact)
    if h != CHECKPOINT or name != "prefix-2304":
        raise ValueError("Require the original trained Compact model")
    audit, selected, prompts = sample(args.root, path)
    meta = dict(sample=selected, audit=audit, teacher=TARGET, data=DATA_SHA, limit=CAP, model=name,
                checkpoint=h, release=os.environ["REUSE_COMMIT"], torch=str(torch.__version__),
                inputs=digest(prompts), policies=list(POLICIES), comparisons=COMPARISONS)
    write_json(args.out/"inputs.json", meta)
    eos = set(read(path/"generation_config.json")["eos_token_id"])
    net = target_model(path, device="cpu", disable_mmap=True)
    draft = CompactDraft(model, net, "fresh")
    data = args.out/"progress.jsonl"
    cases = []
    with data.open("x") as stream:
        for i, prompt in enumerate(prompts):
            capture = Capture(net, {}, extra_layers=model.c.taps)
            answer, _ = generate(capture, torch.tensor([prompt]), None, CAP, eos)
            if (not answer or any(t in eos for t in answer[:-1])
                    or answer[-1] not in eos and len(answer) != CAP):
                raise ValueError("Invalid greedy answer")
            hidden = capture.finish(len(prompt)+len(answer)-1)
            trajectories = replay(draft, prompt, answer, hidden)
            row = dict(prompt=selected[i]["prompt"], answer=digest(answer), length=len(answer),
                       stopped=answer[-1] in eos, paths=trajectories)
            check([row], [selected[i]])
            append(stream, row)
            cases.append(row)
            print("COMPACT CASE", i, len(answer), flush=True)
    h = sha_file(data)
    if checked_lines(data, h) != cases:
        raise ValueError("Stored trajectories changed")
    totals = summarize(cases, selected)
    write_json(args.out/"complete.json", dict(sha256=h, threads=torch.get_num_threads(),
               inputs=sha_file(args.out/"inputs.json"), totals=totals))
    print("PAIRED", totals, flush=True)


def main():
    p = argparse.ArgumentParser()
    for key in ("root", "out", "compact"):
        p.add_argument("--"+key, type=Path, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
