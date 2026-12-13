"""Authenticate all three synchronized students and the original Compact controls."""
from __future__ import annotations

from dataclasses import asdict
import re

import torch

from ..candidate_retention import sha_file
from ..native_export_contract import TARGET
from ..refresh_warmup import sample_cuts
from .artifacts import digest, read
from .compact import Config
from .diagnostic import read_compact
from .retrieval_benchmark import PILOT, checkpoint
from .revisit import ORIGINAL
from .score_memory import ARMS, ScoreMemory
from .score_train import check
from .selection import FEATURES
from .shortlist_train import LIMIT, fingerprint
from .supervision import selection
from .train import DATA_SHA


TRAIN_RELEASE = "dfe978249611426b6ed2c274d6e01e29fe25147d"
CONTEXT_RELEASE = "c9e911be44717fe6f7951513f81d5091f87aa098"
BASES = ("compact", "compact-read")
MODELS = (*BASES, *ARMS)


def trace(rows):
    """Reconstruct all 2,048 reply indices and the sampled starting positions."""
    order = selection(rows, 8*2304)
    if digest(order) != ORIGINAL:
        raise ValueError("Training order changed")
    value = digest([])
    for i, j in enumerate(order[:8*LIMIT]):
        cuts = sample_cuts(len(rows[j]["completion_ids"]), 64, 42, i)
        value = digest([value, i, j, cuts])
    return value


def verify(manifest, contexts):
    check(manifest["progress"])
    spec = manifest["signature"]
    hashes = manifest["checkpoints"]
    expected = dict(model=asdict(Config()), mode="prefix", teacher=TARGET, data=DATA_SHA,
                    seed=42, order=ORIGINAL, batch=8, anchors=64, steps=2304,
                    gpu="cpu", release=TRAIN_RELEASE, torch=str(torch.__version__),
                    selection=FEATURES, limit=LIMIT, initial_sha256=spec["initial_sha256"],
                    arms=list(ARMS), threads=16, contexts=sha_file(contexts/"contexts.json"))
    if (digest(expected) != digest(spec) or set(hashes) != {k+".pt" for k in ARMS}
            or len(set(hashes.values())) != len(ARMS)
            or read(contexts/"contexts.json")["release"] != CONTEXT_RELEASE
            or any(not re.fullmatch("[0-9a-f]{64}", h) for h in
                   (*hashes.values(), manifest["progress"]["sampling"], spec["initial_sha256"]))):
        raise ValueError("Different source, supervision, context or checkpoint set")


def restore(path, manifest, arm):
    sha = sha_file(path)
    if (arm not in ARMS or path.name != arm+".pt"
            or sha != manifest["checkpoints"][path.name]):
        raise ValueError("Expected the recorded fixed checkpoint")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    spec = manifest["signature"]
    if (set(payload) != {"arm", "signature", "step", "model", "sampling"}
            or payload["step"] != LIMIT or payload["arm"] != arm
            or digest(payload["signature"]) != digest(spec)
            or payload["sampling"] != manifest["progress"]["sampling"]):
        raise ValueError("Changed training recipe, study arm or starting positions")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        model = ScoreMemory(arm)
    if fingerprint(model) != spec["initial_sha256"]:
        raise ValueError("Initial weights changed")
    model.load_state_dict(payload["model"], strict=True)
    return model.eval().bfloat16().requires_grad_(False), sha


def load(study, folder, contexts):
    manifest = read(folder/"trained.json")
    verify(manifest, contexts)
    models, hashes = {}, {}
    for key in BASES:
        path, name, expected = checkpoint(study, PILOT, key)
        actual, models[key], hashes[key] = read_compact(path)
        if (name, expected) != (actual, hashes[key]):
            raise ValueError("Different Compact control")
    for name in ARMS:
        models[name], hashes[name] = restore(folder/(name+".pt"), manifest, name)
    return models, hashes, manifest
