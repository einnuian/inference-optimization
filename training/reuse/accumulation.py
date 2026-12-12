"""Match the same turn stream at different gradient accumulation lengths."""

from __future__ import annotations

from .revisit import ORIGINAL
from .selection import FEATURES

REFERENCE = 8
TURNS = 18432
BATCHES = (64, 512)


def update_count(batch):
    if type(batch) is not int or batch not in BATCHES:
        raise ValueError("Use 64 or 512 turns for a larger update")
    return TURNS // batch


def validate(args):
    steps = update_count(args.turns_per_update)
    if (
        args.gpu not in ("A6000", "L40", "L40S")
        or not args.features
        or args.limit != steps
        or args.mode != "overlap"
        or args.anchors != 64
        or args.chunk != 64
        or args.sampler != "matched"
        or getattr(args, "capacity", None) is not None
        or getattr(args, "revisit", None) is not None
    ):
        raise ValueError("Require one full pass of the matched 64-start overlap experiment")


def schedule(batch, milestones):
    """Use the learning rate at each batch endpoint and skip incomplete validation steps."""
    update_count(batch)
    ratio = batch // REFERENCE
    return ratio, {s // ratio for s in milestones if s % ratio == 0}


def signature(batch):
    steps = update_count(batch)
    return dict(batch=batch, steps=steps, limit=steps, update_by="end_turn_8")


def verify(spec):
    expected = dict(
        signature(spec["batch"]),
        order=ORIGINAL,
        mode="overlap",
        seed=42,
        gpu="A6000|l40|l40s",
        sampler="matched",
        anchors=64,
        chunk=64,
        selection=FEATURES,
    )
    if (
        any(spec.get(k) != v for k, v in expected.items())
        or {"revisit", "intervention", "capacity"} & spec.keys()
    ):
        raise ValueError("Changed the common inputs to the batch comparison")


def check_counts(spec, progress):
    from .capacity import expected_counts

    verify(spec)
    starts, labels = expected_counts("overlap-matched-64-2304")
    if (
        progress["step"] != spec["steps"]
        or progress["validated"] != spec["steps"]
        or progress.get("rows") != labels
        or progress.get("anchors") != starts
    ):
        raise ValueError("Changed the number of starts or labels for the batch comparison")
