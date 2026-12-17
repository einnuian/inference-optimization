"""Matched continuation from the saved prefix run at update 1,947.

The original job keeps its data and weights. This separate arm replaces an
eligible first turn only when an unused public group has the very same source
and answer length. Identical lengths give identical sampled token offsets.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, Counter
from contextlib import closing
import fcntl
import os
from pathlib import Path
import random
import signal

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .alignment import ExtraRows, PUBLIC_SHA
from .artifacts import device_info, digest, read, snapshot, target_model
from .supervision import selection
from .train import (BATCH, STEPS, atomic_save, candidate, check_data, evaluate, gc_after_training,
                    recipe, request_stop, train)

START = 1947
PARENT = "adcd65113cab0e5d2965c3a8cb53231b0b829254"
STATE_SHA = "1ba652c59d8beea6f80d0f028cbdc8157ca10de42c98df2c05d6180d19379ed8"
CANDIDATE_SHA = "01af2f6b7dcbd6d0a83332d8ae298a691537465530fff36c5687462ac714a17b"


class Substitution:
    def __init__(self, local, public, order, start, seed=20261212):
        if start < 0 or start >= len(order) or len(set(order)) != len(order):
            raise ValueError("The training order must sample without replacement")
        self.local, self.public, self.swap = local, public, {}
        buckets = defaultdict(list)
        for j in random.Random(seed).sample(range(len(public)), len(public)):
            buckets[public.sources[j], public.lengths[j]].append(j)
        selected = Counter()
        length = 0
        for i in order[start:]:
            a = local[i]
            if a["turn_index"] not in (1, 2):
                continue
            group = buckets[a["source"], len(a["completion_ids"])]
            if group:
                j = group.pop()
                b = public[j]
                if (a["group_id"] == b["group_id"] or a["source"] != b["source"]
                        or len(a["completion_ids"]) != len(b["completion_ids"])):
                    raise ValueError("Invalid public replacement")
                self.swap[i] = j
                selected[b["source"]] += 1
                length += len(b["completion_ids"])
        if not self.swap:
            raise ValueError("No eligible first turns")
        self.provenance = dict(pool=PUBLIC_SHA, initial=STATE_SHA, start=start, seed=seed,
                               pairs=digest(sorted(self.swap.items())), count=len(self.swap),
                               sources=dict(selected), replaced_tokens=length)

    def __getitem__(self, i):
        return self.public[self.swap[i]] if i in self.swap else self.local[i]

    def __len__(self):
        return len(self.local)


def convert(ck, best, expected, child):
    if (ck["signature"] != expected or best["signature"] != expected
            or ck["progress"]["step"] != START or ck["progress"]["best"] != best["best"]
            or not ck["optimizer"]["state"] or "rng" not in ck or "cuda_rng" not in ck):
        raise ValueError("Wrong optimizer or parent state")
    return dict(ck, signature=child), dict(best, signature=child)


def prepare(folder, base, order, study):
    state = base/"prefix-1947-state.pt"
    selected = base/"prefix-1536.pt"
    if sha_file(state) != STATE_SHA or sha_file(selected) != CANDIDATE_SHA:
        raise ValueError("Parent changed")
    normal = dict(recipe("prefix", "A6000", order), limit=STEPS)
    child = dict(normal, intervention=study)
    if (folder/"last.pt").exists():
        if read(folder/"experiment.json") != study:
            raise ValueError("Incompatible intervention")
        return
    ck, best = convert(torch.load(state, map_location="cpu", weights_only=True),
                       torch.load(selected, map_location="cpu", weights_only=True),
                       dict(normal, release=PARENT), child)
    atomic_save(candidate(folder, best["best"]), best)
    write_json(folder/"experiment.json", study)
    atomic_save(folder/"last.pt", ck)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    args.mode, args.gpu, args.limit = "prefix", "A6000", STEPS
    study = args.root/"research-reuse-dec12"
    args.out = study/"training"/os.environ["REUSE_COMMIT"]/"A6000-matched-extra"
    args.out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    folder = args.root/"data/local-round1"
    with (args.out/"lease").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (args.out/"evaluated.json").exists():
            return
        with closing(RegeneratedRows(folder/"train.jsonl", split="train", revision=TARGET)) as local, \
                closing(RegeneratedRows(folder/"validation-selection.jsonl", split="validation_selection",
                                        revision=TARGET)) as valid:
            check_data(folder, local, valid)
            with closing(ExtraRows(args.pool, local.groups | valid.groups)) as public:
                order = selection(local, BATCH*STEPS)
                view = Substitution(local, public, order, START*BATCH)
                prepare(args.out, study/"diagnostics/progression", order, view.provenance)
                print("Matched continuation", view.provenance, flush=True)
                if args.prepare:
                    return
                runtime = device_info("A6000")
                path = snapshot(args.root)
                target = target_model(path)
                model = train(args, target, view, valid, runtime, intervention=view.provenance)
                gc_after_training()
                evaluate(args.out, target, model, path, runtime)


if __name__ == "__main__":
    main()
