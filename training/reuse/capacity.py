"""Choose a training recipe on the original screen, then isolate two extra layers."""

from dataclasses import replace
import re

import torch

from ..candidate_retention import sha_file
from .artifacts import read
from .compact import Mixer
from .revisit import RULES, STARTS, LABELS, PASSES
from .selection import FEATURES

# Keep the same order to settle an exact tie in the three validation metrics.
PRIMARY = {
    "prefix-2304": ("prefix", 64, None),
    "overlap-matched-64-2304": ("overlap", 64, None),
    "overlap-matched-512-2304": ("overlap", 512, None),
}
OPTIONS = {**PRIMARY, **{f"overlap-matched-64-{r}-2304": ("overlap", 64, r) for r in RULES}}
INITIALIZATION = dict(extra_layers=2, seed=4242, residual_outputs="zero")


@torch.no_grad()
def deepen(model):
    """Append identity residuals after initializing every common parameter."""
    if model.c.layers != 2 or len(model.mixers) != 2 or model.features.weight.device.type != "cpu":
        raise ValueError("Extend a newly initialized two-layer CPU model before optimization")
    model.c = replace(model.c, layers=4)
    for layer in model.mixers:
        layer.c = model.c
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(INITIALIZATION["seed"])
        for _ in range(INITIALIZATION["extra_layers"]):
            layer = Mixer(model.c)
            layer.out.weight.zero_()
            layer.down.weight.zero_()
            model.mixers.append(layer)
    return model


def key_for(name):
    if name not in OPTIONS:
        raise ValueError("No registered reference for this capacity test")
    return name.removesuffix("-2304") + "-deep-2304"


def rank(scores):
    if set(scores) not in (set(PRIMARY), set(OPTIONS)):
        raise ValueError("Provide the three main recipes or include all three repeat rules")
    for values in scores.values():
        if (
            len(values) != 3
            or any(type(x) is not int for x in values)
            or not 0 <= values[1] <= values[2] <= 128
            or not values[2] + values[1] <= values[0] <= values[2] + 6 * values[1]
        ):
            raise ValueError("Invalid consecutive matches on the selection panel")
    return max((name for name in OPTIONS if name in scores), key=lambda name: tuple(scores[name]))


def winner(record):
    name = rank(record["scores"])
    if (
        record["init"] != INITIALIZATION
        or record["parent"] != name
        or record["panel"] != FEATURES
        or record["windows"] != 128
        or not all(re.fullmatch("[0-9a-f]{64}", record[k]) for k in ("weights", "replay"))
    ):
        raise ValueError("Inconsistent capacity comparison")
    return name


def choose(panel, replay):
    """The additional 256 windows have no role in recipe selection."""
    from .paired import load

    if sha_file(panel / "complete.json") != FEATURES:
        raise ValueError("Use the original validation panel")
    weights = read(replay / "complete.json")["revisions"]
    rows = load([panel, replay])
    screen = [r for r in rows if r["panel"] == "selection"]
    if len(screen) != 128 or len(rows) != 384:
        raise ValueError("Unpaired validation panels")
    scores = {}
    for name in weights:
        hits = [r["models"][name]["hits"] for r in screen]
        scores[name] = [sum(hits), sum(x >= 2 for x in hits), sum(x >= 1 for x in hits)]
    name = rank(scores)
    plan = dict(
        scores=scores,
        windows=len(screen),
        panel=FEATURES,
        replay=sha_file(replay / "complete.json"),
        parent=name,
        weights=weights[name],
        init=INITIALIZATION.copy(),
    )
    winner(plan)
    return plan


def configure(args):
    """Choose the recipe. Load no previous weights into the new training run."""
    if (
        not args.features
        or not args.capacity_replay
        or args.gpu == "cpu"
        or args.limit != 2304
        or args.sampler != "matched"
        or args.chunk != 64
        or args.anchors != 64
        or args.revisit is not None
    ):
        raise ValueError("Use the common selection panel and a full matched GPU run")
    args.capacity = choose(args.features, args.capacity_replay)
    args.mode, args.anchors, args.revisit = OPTIONS[args.capacity["parent"]]
    return args


def expected_counts(parent):
    _, cap, rule = OPTIONS[parent]
    if rule:
        return STARTS * PASSES, LABELS * PASSES
    return (1167256, 8105875) if cap == 64 else (7639710, 53198004)


def check_progress(parent, progress):
    starts, labels = expected_counts(parent)
    if (
        progress["step"] != 2304
        or progress["validated"] != 2304
        or progress["rows"] != labels
        or (OPTIONS[parent][0] == "overlap" and progress.get("anchors") != starts)
    ):
        raise ValueError("Depth comparison changed the number of supervised examples")
