"""Reconstruct the two passes used for the local DSpark and DFlash exports."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path

from ..audit_training_exposure import collect
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from ..screened_inputs import checked_manifest
from ..training_eligibility import EligibleTrainingTurns
from . import accumulation, dspark_updates
from .artifacts import digest, read
from .supervision import selection

PASSES = 2
REFERENCE_BATCH = dspark_updates.BATCH
REFERENCE_STEPS = PASSES * dspark_updates.PER_PASS
TURNS = REFERENCE_BATCH * REFERENCE_STEPS
STEPS = TURNS // accumulation.REFERENCE
EPOCH_ENDS = (STEPS // 2, STEPS)
CONTROL_ENDS = (REFERENCE_STEPS // 2, REFERENCE_STEPS)
CONTROL_GPUS = ("A6000", "L40", "L40S", "H100", "H100-PCIe")
COUNTS = (57_695_503, 16_211_186)


def validate(args):
    control = getattr(args, "matched_accumulation", False)
    allowed = CONTROL_GPUS if control else ("H100-PCIe",)
    steps, batch = ((REFERENCE_STEPS, REFERENCE_BATCH) if control else (STEPS, accumulation.REFERENCE))
    if (args.gpu not in allowed or args.mode != "prefix" or args.limit != steps
            or args.turns_per_update != batch or args.anchors != 64
            or args.sampler != "matched" or args.chunk != 64 or args.dspark_recipe
            or any(getattr(args, name, None) is not None for name in
                   ("features", "continuation", "gate", "init_seed", "capacity",
                    "capacity_replay", "revisit", "pause_after"))):
        raise ValueError("Require the two-pass Compact recipe for the selected update size")


def register(args, sig, audit, scale):
    """Align validation and the learning-rate index by replies seen."""
    validate(args)
    batch = args.turns_per_update
    if batch == accumulation.REFERENCE:
        sig.update(steps=STEPS, batch=batch, matched_round1=audit)
        return EPOCH_ENDS
    if (batch != scale * accumulation.REFERENCE or args.limit * batch != TURNS
            or audit["turns"] != TURNS or audit["tokens"] != COUNTS[0]
            or audit["order_sha256"] != sig["order"] or sig["limit"] != args.limit):
        raise ValueError("Different data order or learning-rate schedule")
    sig.update(steps=args.limit, batch=batch, matched_round1=audit)
    sig.update(update_by="end_turn_8", control="matched-accumulation-v1")
    return CONTROL_ENDS


def check_counts(progress, sig):
    if sig["batch"] == accumulation.REFERENCE:
        if progress["tokens"] != sig["matched_round1"]["tokens"] or progress["step"] != STEPS:
            raise ValueError("Completed training differs from the reference token count")
        return
    if ((progress["tokens"], progress["rows"]) != COUNTS or progress["step"] != sig["steps"]
            or progress["validated"] != sig["steps"] or progress["step"] * sig["batch"] != TURNS):
        raise ValueError("Different two-pass exposures, supervised positions or validation steps")


def compare_batches(lengths, order, records, batch=REFERENCE_BATCH):
    if len(records) * batch != len(order):
        raise ValueError("Missing reference batches")
    total = 0
    for i, record in enumerate(records):
        indices = order[i * batch:(i + 1) * batch]
        inputs = sum(lengths[j][0] for j in indices)
        answers = sum(lengths[j][1] for j in indices)
        work = record["training_work"]
        expected = dict(turn_exposures=batch, teacher_backbone_calls=batch, input_tokens=inputs,
                        teacher_token_rows=inputs, assistant_input_tokens=answers)
        if record["step"] != i + 1 or any(work[k] != value for k, value in expected.items()):
            raise ValueError(f"Different token counts for reference batch {i + 1}")
        total += inputs
    return total


def verify(root, train, valid):
    source = checked_manifest(train, valid)
    eligible = EligibleTrainingTurns(train)
    if len(train) != dspark_updates.TURNS or len(eligible) != len(train):
        raise ValueError("The original set of eligible replies changed")
    order = dspark_updates.order()[:TURNS]
    with train.path.open("rb") as stream:
        lengths = [(len(r["prompt_ids"]) + len(r["completion_ids"]), len(r["completion_ids"]))
                   for r in map(json.loads, stream)]
    panel = [valid[i]["id"] for i in selection(valid, 128)]
    refs = {}
    for name in ("dspark", "dflash"):
        folder = root / "study-local-round1" / f"{name}-s42"
        meta = read(folder / "run.json")
        finished = read(folder / "training-complete.json")
        expected = dict(method=name, purpose="study", teacher_revision=TARGET, train_sha256=train.sha256,
                        selection_sha256=valid.sha256, world_size=1, epochs=PASSES,
                        seed=dspark_updates.SEED, global_batch=REFERENCE_BATCH, total_steps=REFERENCE_STEPS,
                        training_eligibility=eligible.receipt, screened_export=source)
        if (any(meta[k] != value for k, value in expected.items())
                or meta["native_validation_panel"]["ordered_ids"] != panel
                or finished["optimizer"]["checkpoint_step"] != REFERENCE_STEPS
                or finished["allocation"]["name"] != "NVIDIA H100 PCIe"
                or read(folder / "selected.json")["epoch"] != PASSES):
            raise ValueError(f"Inconsistent {name} training records")
        records, _ = collect(folder / "optimizer-work.jsonl", REFERENCE_STEPS)
        inputs = compare_batches(lengths, order, records)
        refs[name] = finished["checkpoint_sha256"]
    return order, dict(references=refs, matching_batches_per_model=REFERENCE_STEPS, passes=PASSES,
                       eligible=len(eligible), distinct_replies=len(set(order)), turns=len(order),
                       tokens=inputs, order_sha256=digest(order), validation_sha256=digest(panel))


def main():
    from .train import check_data
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    root = p.parse_args().root
    data = root / "data/local-round1"
    with closing(RegeneratedRows(data / "train.jsonl", split="train", revision=TARGET)) as train, \
            closing(RegeneratedRows(data / "validation-selection.jsonl",
                                    split="validation_selection", revision=TARGET)) as valid:
        check_data(data, train, valid)
        print(json.dumps(verify(root, train, valid)[1], indent=2))


if __name__ == "__main__":
    main()
