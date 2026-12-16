"""Check whether a candidate's own successor features add predictive information."""
from __future__ import annotations

import numpy as np

from .leaf_report import paired, resample
from .route_inputs import arguments
from .successor import SHIFTS, SPECIFICITY
from .successor_compare import run


def compare(rows):
    """Report paired calls and log loss. Resample whole prompts within each source."""
    if not rows or len({r["prompt"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicated validation prompts")
    groups = [x["source"] for x in rows]
    w = resample(groups)
    support = np.array([x["present"] for x in rows])
    n = w @ support
    if (n <= 0).any():
        raise ValueError("Missing in-shortlist labels")
    pairs = [("current", "shape"), ("shape", "aligned"), ("rotated", "aligned"),
             ("shape", "augmented"), ("aligned", "augmented")]
    pairs += [(k, "augmented") for k, shift in SHIFTS.items() if shift]
    result = []
    for base, model in pairs:
        a, b = ([x[k] for x in rows] for k in (base, model))
        if min(sum(a), sum(b)) <= 0:
            raise ValueError("Missing comparison")
        def delta(suffix):
            return np.array([x[base+suffix]-x[model+suffix] for x in rows])
        losses = delta("_nll")
        low, high = np.quantile(np.einsum("ij,j->i", w, losses)/n, [.025, .975])
        result.append(dict(before=base, after=model, prompts=len(rows), labels=int(support.sum()),
                           base_calls=sum(a), calls=sum(b), break_even=sum(a)/sum(b),
                           nats_saved=losses.sum()/support.sum(), nats_low=low, nats_high=high,
                           correct_gain=int(-delta("_correct").sum()), **paired(a, b, w)))
    return result


if __name__ == "__main__":
    run(arguments(), modes=SPECIFICITY, contrast=compare)
