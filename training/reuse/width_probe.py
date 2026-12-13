"""Compare twelve exact step-256 checkpoints on the same frozen additional groups."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import read, snapshot, target_model
from .compact import CompactDraft
from .decode import decode_head
from .diagnostic import compact_models, hit_length
from .first_choices import measure
from .mtp_tree import propose
from .paired import export, load
from .readout import frames
from .rounding import platform
from .selection import FEATURES
from .width_students import COHORTS


SOURCES = {"history": "972d148c5030e5eea2012bd2c9720efbb051865756921090ec8e62896c87be8c",
           "coverage": "eb1a9004ebec6c9136e353f63dc90341b73e3a825a53cab8bb60a7610e2368f3"}


def prior(history, coverage):
    reference = {}
    for key, folder in (("history", history), ("coverage", coverage)):
        if sha_file(folder/"windows.csv") != SOURCES[key]:
            raise ValueError("Use the original control panel")
        with (folder/"windows.csv").open() as f:
            for r in csv.DictReader(f):
                index = int(r["window"]), r["model"]
                metrics = {m: int(r[m]) for m in ("length", "base", "chain", "tree15", "tree31")}
                if reference.setdefault(index, metrics) != metrics:
                    raise ValueError("Inconsistent common control")
    if set(reference) != {(i, name) for c in COHORTS.values() for _, name, _ in c.values()
                          for i in range(1, 257)}:
        raise ValueError("Missing prior comparison")
    return reference


def evaluate(model, wrapper, frame):
    first = frame["previous"][:1]
    truth = frame["greedy"]
    memory = model.memory(frame["memory"])
    hidden = model(memory, first.new_tensor([len(memory)]), wrapper.embed(first))
    base = wrapper.logits(hidden)
    grid = propose(wrapper.markov_head, base, first, "recursive")
    chain = grid.chain()
    if not torch.equal(chain, decode_head(wrapper, base, first)):
        raise ValueError("Transition table changed the independent chain")
    return dict(length=len(truth), base=hit_length(base[0].argmax(-1).tolist(), truth),
                chain=hit_length(chain[0].tolist(), truth), **measure(grid, truth))


@torch.inference_mode()
def run(args):
    if sha_file(args.features/"complete.json") != FEATURES or torch.get_num_threads() != 16:
        raise ValueError("Changed reference panel or thread count")
    reference = prior(args.history, args.coverage)
    ids = {name: (key, int(tag.rsplit("-", 1)[-1])) for tag, c in COHORTS.items()
           for key, (_, name, _) in c.items()}
    expected = {name: sha for c in COHORTS.values() for _, name, sha in c.values()}
    study = args.root/"research-reuse-dec12"
    paths = [study/d/"fixed-0256.pt" for c in COHORTS.values() for d, _, _ in c.values()]
    models, hashes = compact_models(paths)
    if hashes != expected:
        raise ValueError("Unregistered model or weight change")
    net = target_model(snapshot(args.root), device="cpu", disable_mmap=True)
    drafts = {k: CompactDraft(v, net, "fresh") for k, v in models.items()}
    rows = []
    cases = set()
    for frame, label in zip(frames(args.features), load([args.features]), strict=True):
        if label["panel"] != "additional":
            continue
        if frame["id"] != label["id"] or label["group"] in cases:
            raise ValueError("Changed order or repeated conversation")
        cases.add(label["group"])
        i = len(cases)
        for name, model in models.items():
            measured = evaluate(model, drafts[name], frame)
            former = reference[i, name]
            if measured["length"] != former["length"]:
                raise ValueError("Different horizon")
            key, seed = ids[name]
            same = int(all(measured[k] == v for k, v in former.items()))
            rows.append(dict(window=i, model=key, seed=seed, **measured, same_prior=same))
        if i % 16 == 0:
            print("BRANCH", i, "changed", sum(1-r["same_prior"] for r in rows), flush=True)
    if len(cases) != 256 or len(rows) != 3072:
        raise ValueError("Incomplete history or coverage trial")
    args.out.mkdir(parents=True, exist_ok=False)
    table = args.out/"paths.csv"
    table.write_text(export(rows))
    write_json(args.out/"study.json", dict(release=os.environ["REUSE_COMMIT"], features=FEATURES,
               checkpoints=hashes, source=SOURCES, platform=platform(), paths=sha_file(table)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("root", "features", "history", "coverage", "out"):
        parser.add_argument("--"+k, type=Path, required=True)
    run(parser.parse_args())
