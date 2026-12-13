"""Trace frozen local replies to their generation shards and check both final splits."""
from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path

from ..completed_corpus import HASH, RUNG, TRAIN, VAL, verify_lineage
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from ..screened_inputs import checked_manifest
from .artifacts import read
from .train import DATA_SHA
from .validation_sample import origin_index, verify_splits

EXPORTS = 55


def audit_local(root: Path) -> tuple[dict, dict]:
    """Return the audit and training origins together after one pass over the sources."""
    folder = (root / "data" / RUNG).resolve()
    if HASH(folder / "manifest.json") != DATA_SHA:
        raise ValueError("The frozen local manifest changed")
    manifest = read(folder / "manifest.json")
    if manifest["rung"] != RUNG or len(manifest["generation_exports"]) != EXPORTS:
        raise ValueError("Unexpected local corpus or generation export count")
    verify_lineage(folder, manifest)
    shards = []
    for entry in manifest["generation_exports"]:
        directory = Path(entry["directory"])
        sha = read(directory / "manifest.json")["files"]["turns.jsonl"]
        shards.append(dict(shard=str((directory / "turns.jsonl").relative_to(folder)), sha256=sha))

    source = origin_index(manifest)
    with closing(RegeneratedRows(folder / "train.jsonl", split=TRAIN, revision=TARGET)) as train, \
            closing(RegeneratedRows(folder / "validation-selection.jsonl", split=VAL, revision=TARGET)) as valid:
        bound = checked_manifest(train, valid)
        _, audit = verify_splits(train, valid, source)
        if audit["shared_prompt_ids"]:
            raise ValueError("A prompt occurs in both training and validation")

    # The final assignment can move full selection groups into training.
    with (folder / "group-assignments.jsonl").open() as stream:
        assignments = {r["group_id"]: r["split"] for r in map(json.loads, stream)}
    if (len(assignments) != len(train.groups) + len(valid.groups)
            or any(assignments.get(g) != rows.split for rows in (train, valid) for g in rows.groups)):
        raise ValueError("Local groups disagree with the frozen split assignments")

    with (folder / "original-screen/excluded-turns.jsonl").open() as stream:
        excluded = {r["turn_id"]: r["group_id"] for r in map(json.loads, stream)}
    omitted = {key: group for key, (_, (_, group, _, _)) in source.items() if group not in assignments}
    if omitted != excluded or len(source) != len(train) + len(valid) + len(excluded):
        raise ValueError("Generation exports disagree with the excluded replies")
    origins = {key: shards[index].copy() for key, (index, (_, group, _, _)) in source.items()
               if group in train.groups}
    audit.update(bound, excluded_turns=len(excluded))
    return audit, origins


def verify_local(root: Path) -> dict:
    """Return split counts and provenance without including any prompt text or tokens."""
    return audit_local(root)[0]


def local_origins(root: Path) -> dict:
    """Map each training reply ID to its original turns file and file checksum."""
    return audit_local(root)[1]
