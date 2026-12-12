"""Compare all three compact drafters at the same update on one physical card."""
from __future__ import annotations

from dataclasses import asdict

import torch

from ..candidate_retention import sha_file
from ..native_export_contract import TARGET
from .artifacts import digest, read
from .compact import Compact, Config
from .extra import PARENT, PUBLIC_SHA, START, STATE_SHA
from .train import ANCHORS, BATCH, DATA_SHA, SEED, STEPS

ARMS = {"compact": "prefix", "compact-uniform": "uniform", "compact-extra": "extra"}


def validate_training(metadata):
    """Even when the selected checkpoint predates the fork, compare the final states."""
    if set(metadata) != set(ARMS):
        raise ValueError("Expected three training runs")
    ref = metadata["compact"]["signature"]
    shared = dict(model=asdict(Config()), teacher=TARGET, data=DATA_SHA, seed=SEED,
                  order=ref["order"], batch=BATCH, anchors=ANCHORS, steps=STEPS, limit=STEPS,
                  gpu="A6000", torch=ref["torch"])
    for key, role in ARMS.items():
        m = metadata[key]
        sig, prog = m["signature"], m["progress"]
        if prog["step"] != STEPS or prog["validated"] != STEPS:
            raise ValueError("Incomplete training")
        expected = dict(shared, mode="uniform" if role == "uniform" else "prefix", release=PARENT)
        if role == "extra":
            change = sig.get("intervention", {})
            if (change.get("initial") != STATE_SHA or change.get("pool") != PUBLIC_SHA or
                    change.get("start") != BATCH*START or not 1 <= change.get("count", 0) <= BATCH*(STEPS-START)
                    or change["count"] != sum(change["sources"].values())):
                raise ValueError("Unrecognized training intervention")
            expected.update(intervention=change, release=sig["release"])
        if digest(sig) != digest(expected):
            raise ValueError("Training objectives, data or sampling order differ")


def fixed_runs(args):
    """Use the exact weight digests already measured in the CPU replay."""
    folders = {"compact": args.compact, "compact-uniform": args.equal_weight,
               "compact-extra": args.matched_extra}
    if any(d is None for d in folders.values()) or args.final_replay is None:
        raise ValueError("Supply the three training directories and the final validation replay")
    replay = read(args.final_replay/"complete.json")
    if (replay["data"] != DATA_SHA or replay["teacher"] != TARGET or not replay["replay"] or
            sha_file(args.final_replay/"predictions.jsonl") != replay["sha256"]):
        raise ValueError("Missing or changed validation evidence")
    meta = {k: read(folder/"trained.json") for k, folder in folders.items()}
    validate_training(meta)
    if meta["compact-extra"]["signature"]["intervention"] != read(args.matched_extra/"experiment.json"):
        raise ValueError("Data substitution changed")
    runs = {}
    for key, role in ARMS.items():
        ck = folders[key]/"last.pt"
        sha = replay["revisions"][f"{role}-{STEPS}"]
        if sha_file(ck) != sha:
            raise ValueError("Weights differ from the final validation replay")
        runs[key] = ck, sha, meta[key]
    return runs


def load_final(run):
    ck, sha, meta = run
    state = torch.load(ck, map_location="cpu", weights_only=True)
    if (digest(state["signature"]) != digest(meta["signature"]) or
            digest(state["progress"]) != digest(meta["progress"])):
        raise ValueError("Optimizer snapshot and training receipt disagree")
    model = Compact()
    model.load_state_dict(state["model"], strict=True)
    return model.eval().requires_grad_(False).bfloat16().cuda(), sha
