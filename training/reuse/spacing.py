"""Spread full seven-token windows across each reply at fixed training exposure."""
from __future__ import annotations

import random

from ..refresh_warmup import sample_cuts

CAP, SLOTS = 64, 7


def spread(length, seed, cursor):
    """Rotate a regular grid of full starts. Preserve all partial windows and their order.

    Conditional on the number of full starts, each eligible full start has the
    same inclusion probability as in the original draw. Only their dependence
    changes. Shuffle them back into the original full-window slots.
    """
    ref = sample_cuts(length, CAP, seed, cursor)
    if length <= CAP:
        return ref
    size = length - SLOTS + 1
    count = sum(c < size for c in ref)
    rng = random.Random(f"{seed}/{cursor}/spacing")
    shift = rng.randrange(size)
    grid = [(shift + j * size // count) % size for j in range(count)]
    rng.shuffle(grid)
    replacement = iter(grid)
    return [next(replacement) if c < size else c for c in ref]


def verify_exposure(progress):
    limits = {256: (129260, 897637, 3235040), 2304: (1167256, 8105875, 28875903)}
    step = progress["step"]
    if step not in limits or progress["validated"] != step or (
            progress["anchors"], progress["rows"], progress["tokens"]) != limits[step]:
        raise ValueError("Changed number of starts, labels or input tokens in spacing comparison")
