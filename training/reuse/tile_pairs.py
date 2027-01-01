"""Schedule and summarize paired tile timings on development quartets."""

import math
from numbers import Real
import random

_SEED = 20261231
_DRAWS = 10_000
_ARMS = ("baseline", "interleaved")


def schedule(n_groups, repeats, *, arms=_ARMS):
    """Yield zero-based repeats and groups, reversing each group's order every second pass."""
    if type(n_groups) is not int or n_groups < 1:
        raise ValueError("Expected a positive integer group count")
    if type(repeats) is not int or repeats < 2 or repeats % 2:
        raise ValueError("Expected a positive even repeat count")
    rng = random.Random(_SEED)
    groups = list(range(n_groups))
    for rep in range(0, repeats, 2):
        count = (n_groups + rng.randrange(2)) // 2
        reverse = set(rng.sample(groups, count))
        for offset in (0, 1):
            rng.shuffle(groups)
            for group in groups:
                order = arms[::-1] if (group in reverse) != bool(offset) else arms
                yield rep + offset, group, order


def _totals(sample):
    baseline, interleaved = zip(*sample)
    try:
        a, b = math.fsum(baseline), math.fsum(interleaved)
    except OverflowError as exc:
        raise ValueError("Timing totals exceed the numeric range") from exc
    speedup = a / b
    if not math.isfinite(speedup) or speedup <= 0:
        raise ValueError("Speedup exceeds the numeric range")
    return a, b, speedup


def summarize(pairs, *, arms=_ARMS):
    """Supply one pair of repeat means per distinct quartet.

    Each bootstrap draw samples whole quartets with replacement. The interval
    uses the empirical 2.5th and 97.5th percentiles of the ratio of totals.
    A single quartet supports a point estimate only.
    """
    if not isinstance(pairs, (list, tuple)) or not pairs:
        raise ValueError("Expected at least one quartet")
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Expected two timings per quartet")
        for x in pair:
            if isinstance(x, bool) or not isinstance(x, Real) or not 0 < x < math.inf:
                raise ValueError("Expected positive finite durations in milliseconds")
    n = len(pairs)
    a, b, speedup = _totals(pairs)
    interval = None
    if n > 1:
        rng = random.Random(_SEED)
        draws = sorted(_totals(rng.choices(pairs, k=n))[2] for _ in range(_DRAWS))
        interval = [draws[math.ceil(p * _DRAWS) - 1] for p in (0.025, 0.975)]
    return {"n_pairs": n, f"{arms[0]}_ms": a / n, f"{arms[1]}_ms": b / n,
            "speedup": speedup, "speedup_ci95": interval}
