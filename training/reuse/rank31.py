"""Cross the search depth with early and late DSpine score scaling."""
from __future__ import annotations

import torch

from .graphdraft import prepare

CHAIN = "graph-grid-31"
FOUR = "graph-tree-four-d31-flex-shared"
FULL = "graph-tree-best31-d31-first31-flex-shared"
CUT = FULL.replace("first31", "first15")
EARLY = FULL.replace("-flex", "-early20-flex")
LATE = FULL.replace("-flex", "-late20-flex")
# Depth, temperature at positions 1 to 15, temperature at positions 16 to 31.
SCALES = {
    CUT: (15, 1, 1), CUT.replace("-flex", "-t20-flex"): (15, 2, 1),
    FULL: (31, 1, 1), FULL.replace("-flex", "-t20-flex"): (31, 2, 2),
    EARLY: (31, 2, 1), LATE: (31, 1, 2),
}
STUDY = {CHAIN: 31, FOUR: 31, **{k: v[0] for k, v in SCALES.items()}}
POLICIES = ("graph-15", "graph-31", *STUDY)


def drafts(weights, target, *, capture=True):
    result = {}
    for name in POLICIES:
        base = FULL if name in (EARLY, LATE) else name
        model = prepare(weights, "dspine", (base,), target, capture=False)[base]
        if name in (EARLY, LATE):
            device = model.model.fc.weight.device
            _, a, b = SCALES[name]
            # Build once outside the graph. Each draft pays for the elementwise multiply.
            model.refiner.slot_scale = torch.tensor([1/a]*15+[1/b]*16, dtype=torch.float32,
                                                     device=device).reshape(31, 1, 1)
        if capture:
            model.capture()
        result[name] = model
    return result


def reference_scores(policy, scores):
    """Build two independently normalized ranges from the original transition logits."""
    if scores.ndim != 4 or scores.shape[1:] != (31, 16, 16):
        raise ValueError("Require the complete DSpine proposal")
    depth, a, b = (31, 1, 1) if policy == FOUR else SCALES[policy]
    first = (scores[:, :15].float()/a).log_softmax(-1)
    if depth == 15:
        return first
    return torch.cat((first, (scores[:, 15:].float()/b).log_softmax(-1)), dim=1)
