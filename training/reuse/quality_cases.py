"""Freeze the first divergence on each distinct pair of historical trajectories."""
from __future__ import annotations

from itertools import combinations
import math

import torch

from ..candidate_retention import sha_file
from .artifacts import digest, read
from .native_panel import requests
from .native_score import collect

RUN = "14404329"
SERIAL = "target/serial"
D31 = "graph-tree-best31-d31-first31-flex-shared"
NATIVE = ("sglang/target", "sglang/dspine")
OBSERVED = (SERIAL, *NATIVE)
SOURCE = {
    "requests.json": "cfe01890b906c23787896dd3a65dfefb819d5607bf94bbdc3d7f4af65f8bc046",
    "controlled/timing.jsonl": "9ef4adc3cfa60c7c8ae52e07211fff3261a70cfaa760397b8e95f21c04a46295",
    "sglang/target/phase-0/timing.jsonl": "1b7d46c47e57f915a74c7784c243a1b72859f8ab6607cdafe8789a48217e2b14",
    "sglang/target/phase-1/timing.jsonl": "f4866f0f846aff19a8c7783f18d877aabf15998af38e0a8f43174a0871df8b35",
    "sglang/dspine/phase-0/timing.jsonl": "db0eeff8420ac27f2d92cb626d45dc8127800e2edb6f8e8c35f603b54801a60f",
    "sglang/dspine/phase-1/timing.jsonl": "d28697d3148c54df1ef4059179fafece165f934e97c98bcab1605b580e5b10f7",
}


def first(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def split_points(outputs):
    """Keep a later fork when two systems share a longer initial segment."""
    cases = {}
    for x, y in combinations(outputs.values(), 2):
        if x == y:
            continue
        j = first(x, y)
        if j < 2 or j == min(len(x), len(y)):
            raise ValueError("Missing preceding control or inconsistent termination")
        cases[tuple(x[:j])] = "fork"
        cases.setdefault(tuple(x[:j-1]), "preceding")
    if not cases:
        common = next(iter(outputs.values()))
        cases[tuple(common[:len(common)//2])] = "identical"
    for prefix, kind in sorted(cases.items(), key=lambda v: (v[1] != "fork", len(v[0]))):
        n = len(prefix)
        reached = {method: ids[n] for method, ids in outputs.items() if tuple(ids[:n]) == prefix}
        if len(reached) < 2 or (len(set(reached.values())) > 1) != (kind == "fork"):
            raise ValueError("Frozen paths disagree with the assigned role")
        yield dict(kind=kind, offset=n, history=list(prefix), reached=reached)


def intervention(case):
    if case["question"] == 4187 and case["kind"] == "fork":
        return sorted(set(case["reached"].values()))
    return []


def study(args):
    root = args.reference
    if any(sha_file(root/f) != sha for f, sha in SOURCE.items()):
        raise ValueError("Changed development run")
    data = read(root/"requests.json")
    if data != requests(args.root, args.study, 24, "dspine-depth", mirrored=True):
        raise ValueError("Different target, checkpoints or questions")
    records, identities = collect(root, data)
    if any(str(meta["slurm"]) != RUN for meta in identities.values()):
        raise ValueError("Unexpected job")
    indices = read(args.study/"panel.json")["identity"]["indices"]
    questions = [indices[int(label)] for label in data["labels"]]
    cases, original = [], {}
    for i in sorted(range(24), key=lambda x: questions[x] != 4187):
        outputs = {}
        for key in OBSERVED:
            a, b = [records[key][r, i]["ids"] for r in (0, 1)]
            if a != b:
                raise ValueError("Original repeats disagree")
            outputs[key] = a
        if records["dspine/"+D31][0, i]["ids"] != outputs[SERIAL]:
            raise ValueError("Historical serial and tree tokens differ")
        original[str(i)] = outputs
        for row in split_points(outputs):
            cases.append(dict(index=i, question=questions[i], **row))
    forks = [c for c in cases if c["kind"] == "fork"]
    if (len({c["index"] for c in forks}) != 19 or len(forks) != 28 or len(cases) != 61
            or [c["offset"] for c in forks if c["question"] == 4187] != [13, 70]):
        raise ValueError("Expected 19 affected questions, 28 forks and 33 comparison prefixes")
    return dict(paths=data["paths"], inputs=data["inputs"], eos=data["eos"], cap=data["cap"],
                source=RUN, prompts=digest(data), cases=cases, original=original)


def scores(values, chosen=None):
    """Compare log probability gaps. Keep tied tokens separate from the chosen ID."""
    pairs = sorted([(float(v[0]), int(v[1])) for v in values], key=lambda x: (-x[0], x[1]))
    if (len(pairs) < 2 or len(set(t for _, t in pairs)) != len(pairs)
            or any(not math.isfinite(s) or not 0 <= t < 151936 for s, t in pairs)):
        raise ValueError("Missing or invalid top scores")
    if chosen is None:
        chosen = pairs[0][1]
    top_ids = [t for s, t in pairs if s == pairs[0][0]]
    if chosen not in top_ids and not (len(top_ids) == len(pairs) and min(top_ids) > chosen):
        raise ValueError("The selected token is inconsistent with the recorded top scores")
    return dict(chosen=chosen, ids=[t for _, t in pairs], logp=[s for s, _ in pairs],
                gap=pairs[0][0]-pairs[1][0])


def describe(row):
    if row.ndim != 1 or not torch.isfinite(row).all():
        raise ValueError("Expected one finite vocabulary vector")
    x = row.float()
    top = x.log_softmax(-1).topk(5)
    return scores(zip(top.values.tolist(), top.indices.tolist()), int(x.argmax()))
