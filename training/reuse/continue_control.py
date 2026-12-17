"""Extend an explicitly short loss control once, preserving the first 256 updates.

Run from the original training release so all source, GPU, seed, sampler and
optimizer checks still apply. Only the stop point changes. The schedule always
used the full 2,304 updates. The old evidence and selected weights remain intact.
"""
from __future__ import annotations

import argparse
import fcntl
from pathlib import Path
import os

import torch

from training.candidate_retention import sha_file, write_json
from training.reuse.artifacts import digest, read
from training.reuse.train import STEPS, atomic_save, candidate, recipe, selection


def prepare(state, best, meta, expected):
    old = dict(expected, limit=256)
    if (state["signature"] != old or best["signature"] != old
            or digest(meta["signature"]) != digest(old)
            or digest(state["progress"]) != digest(meta["progress"])
            or best["best"] != state["progress"]["best"]
            or state["progress"]["step"] != 256
            or state["progress"]["validated"] != 256
            or not state["optimizer"]["state"]
            or "cuda_rng" not in state or "rng" not in state):
        raise ValueError("Require the completed, compatible 256-step control and optimizer")
    new = dict(expected, limit=STEPS)
    return dict(state, signature=new), dict(best, signature=new)


def extend(root, gpu):
    old, dest = (root / f"{gpu}-uniform-{n}" for n in [256, STEPS])
    if (dest / "last.pt").is_file():
        lineage = read(dest / "parent.json")
        if lineage["parent_last"] != sha_file(old / "last.pt"):
            raise RuntimeError("Control state changed since extension")
        return
    meta = read(old / "trained.json")
    order = selection(range(18618), STEPS * 8)
    expected = recipe("uniform", gpu, order)
    selected = old / "selected.pt"
    if meta["selected_sha256"] != sha_file(selected):
        raise ValueError("Selected control weights differ")
    state, best = prepare(
        torch.load(old / "last.pt", map_location="cpu", weights_only=True),
        torch.load(selected, map_location="cpu", weights_only=True), meta, expected)
    dest.mkdir(exist_ok=True)
    with (dest / "lease").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (dest / "last.pt").exists():
            raise RuntimeError("Concurrent extension")
        atomic_save(candidate(dest, best["best"]), best)
        write_json(dest / "parent.json", dict(
            parent_last=sha_file(old / "last.pt"), parent_selected=meta["selected_sha256"],
            script=sha_file(Path(__file__)), release=os.environ["REUSE_COMMIT"],
            step=256, steps=STEPS, parent=old.name))
        atomic_save(dest / "last.pt", state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", choices=["A6000", "L40S", "L40"], required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    extend(args.root, args.gpu)
