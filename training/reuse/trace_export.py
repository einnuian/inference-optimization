"""Export numeric verifier discrepancies from a single fixed-trajectory replay."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

from ..native_export_contract import TARGET
from .artifacts import PANEL_SHA, read
from .summarize import checked_lines


def verify(record, steps):
    changes = record["changes"]
    exact, same = record["identical_logits"], record["identical_states"]
    pos = [c["position"] for c in changes]
    if (steps != record["steps"] or not 0 <= same <= steps or not 0 <= exact <= steps
            or record["different"] != len(pos) or len(pos)+exact > steps
            or pos != sorted(set(pos)) or any(not 1 <= i <= steps for i in pos)):
        raise ValueError("Invalid step or mismatch accounting")
    if any(min(c["reference_margin"], c["alternate_margin"]) < 0 for c in changes):
        raise ValueError("Inconsistent top-two margin")


def export(path):
    study = read(path/"study.json")
    if study["panel"] != PANEL_SHA or study["identity"]["target"] != TARGET:
        raise ValueError("Unexpected prompt set or target weights")
    rows = checked_lines(path/"comparisons.jsonl", study["file"])
    if [r["prompt"] for r in rows] != list(range(1, study["prompts"]+1)) or not rows:
        raise ValueError("Incomplete trajectory")
    names = sorted(rows[0]["comparisons"])
    for row in rows:
        n = row["tokens"]-1
        if sorted(row["comparisons"]) != names or not 1 <= n < study["cap"]:
            raise ValueError("Inconsistent comparisons")
        for name in names:
            record = row["comparisons"][name]
            verify(record, n)
            def values(field):
                return " ".join(str(c[field]) for c in record["changes"])
            yield dict(job=int(study["identity"]["slurm"]), prompt=row["prompt"], comparison=name,
                       predicted=n, identical_states=record["identical_states"],
                       identical_logits=record["identical_logits"], differences=record["different"],
                       max_logit_gap=record["max_logit_gap"], median_margin=record["median_reference_margin"],
                       output_offsets=values("position"), first_changed_layers=values("first_layer"),
                       original_margins=values("reference_margin"), other_margins=values("alternate_margin"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    values = list(export(p.parse_args().path))
    w = csv.DictWriter(sys.stdout, fieldnames=list(values[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(values)
