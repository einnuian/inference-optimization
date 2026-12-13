"""Verify a completed matched three-student training run before replay."""
from __future__ import annotations

from dataclasses import asdict
import re

import torch

from ..candidate_retention import sha_file
from ..native_export_contract import TARGET
from .artifacts import digest, read
from .compact import Compact, Config
from .revisit import ORIGINAL
from .selection import FEATURES
from .shortlist_train import LIMIT, RULES, check_final, fingerprint
from .train import DATA_SHA

TRAIN_RELEASE = "88be95e740b772df62157fe19be1669f88c123cb"


def verify_spec(spec, progress):
    check_final(progress)
    expected = dict(model=asdict(Config()), mode="prefix", teacher=TARGET, data=DATA_SHA,
                    seed=42, order=ORIGINAL, batch=8, anchors=64, steps=2304,
                    gpu="cpu", release=TRAIN_RELEASE, torch=str(torch.__version__),
                    selection=FEATURES, limit=256, initial_sha256=spec["initial_sha256"],
                    arms=list(RULES), maximum=512, candidates=2, complete_slots=7, threads=16)
    if (digest(spec) != digest(expected) or not re.fullmatch("[a-f0-9]{64}", progress["sampling"])
            or progress["primary_positions"] != 626111 or progress["combined_positions"] > 1542924
            or progress["auxiliary_anchors"] > 850568-129260
            or not 0 < progress["extra_teacher_positions"] <= progress["combined_positions"]):
        raise ValueError("Changed training settings, exposure or sample trace")


def read_student(path, state, receipt=None):
    manifest = read(path.parent/"trained.json")
    if receipt is not None and digest(receipt) != digest(manifest):
        raise ValueError("Mismatched shortlist training receipt")
    spec = manifest["signature"]
    progress = manifest["progress"]
    verify_spec(spec, progress)
    arm = state.get("arm")
    if (arm not in RULES or set(state) != {"signature", "sampling", "model", "step", "arm"}
            or state["step"] != LIMIT or state["sampling"] != progress["sampling"]
            or digest(state["signature"]) != digest(spec)
            or path.name != f"{arm}-{LIMIT:04d}.pt"
            or set(manifest["checkpoints"]) != {f"{k}-{LIMIT:04d}.pt" for k in RULES}
            or sha_file(path) != manifest["checkpoints"][path.name]):
        raise ValueError("Require the fixed checkpoint for this exact training run and arm")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        model = Compact()
    if fingerprint(model) != spec["initial_sha256"]:
        raise ValueError("Changed initial Compact parameters")
    model.load_state_dict(state["model"], strict=True)
    return f"prefix-shortlist-{arm}-{LIMIT}", model.bfloat16().eval().requires_grad_(False), \
        manifest["checkpoints"][path.name]
