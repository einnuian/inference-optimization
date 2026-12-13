"""Replicate the CPU training comparison with only the initial weights changed."""
from __future__ import annotations

import hashlib

import torch

from .compact import Compact
from .revisit import ORIGINAL
from .selection import FEATURES

SEEDS = (43, 44)
# Exact counts on the first 2,048 turns from the coverage study (job 14373435).
EXPOSURE = {64: (129_260, 897_637), 512: (850_568, 5_923_351)}


def check_options(args):
    if (args.init_seed not in SEEDS or args.gpu != "cpu" or args.mode != "prefix"
            or args.anchors not in EXPOSURE or args.sampler != "matched"
            or args.chunk != 64 or args.limit != 256 or not args.features
            or getattr(args, "turns_per_update", 8) != 8 or getattr(args, "dspark_recipe", False)
            or any(getattr(args, k, None) is not None for k in (
                "continuation", "gate", "pause_after", "capacity", "capacity_replay", "revisit"))):
        raise ValueError("Use a matched 256-update CPU prefix model for initialization trials")


def draw(seed):
    """Restore the caller's random stream after drawing the initial CPU parameters."""
    if seed not in SEEDS:
        raise ValueError("Unknown initialization seed")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model = Compact()
    digest = hashlib.sha256()
    for name, weights in model.state_dict().items():
        digest.update(name.encode() + b"\0")
        digest.update(weights.contiguous().numpy())
    return model, digest.hexdigest()


def check_counts(cap, progress):
    if (cap not in EXPOSURE or (progress["step"], progress["validated"], progress["tokens"])
            != (256, 256, 3_235_040) or (progress["anchors"], progress["rows"]) != EXPOSURE[cap]):
        raise ValueError("The paired initializations require the original training exposure")


def restore(spec, progress):
    if (spec["mode"] != "prefix" or spec["gpu"] != "cpu" or spec["limit"] != 256
            or spec["steps"] != 2304 or spec["seed"] != 42 or spec["order"] != ORIGINAL
            or spec["selection"] != FEATURES or spec["sampler"] != "matched"
            or spec["chunk"] != 64 or spec["batch"] != 8
            or {"gate", "continuation", "intervention", "capacity", "revisit",
                "update_by", "transfer"} & spec.keys()):
        raise ValueError("The initialization trial changed the training recipe")
    check_counts(spec["anchors"], progress)
    model, initial = draw(spec["init_seed"])
    if spec.get("initial_sha256") != initial:
        raise ValueError("The starting weights differ from the recorded initialization")
    return model
