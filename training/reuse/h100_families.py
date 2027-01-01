"""Audit source, prompt and family diversity without exposing the underlying messages."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from ..acquire_released import verify_file
from ..corpus_sources import EXPECTED_ROWS, REVISION, SHARDS, sha_file
from .artifacts import read
from .h100_corpus import MANIFEST_SHA256, ROWS
from .l40s_inputs import LEDGER
from .shared_selection import held_out
from .train import DATA_SHA

DISPOSITION = "4cae0d16379040cacd279f592e0323b7c4b8fdee7ba5bc1bfffdfe22e64fc25c"


def summarize(records, offsets, selected, held, n):
    """Link retained source IDs back to the complete normalized input history."""
    families, histories, raw_prompts, raw_conversations = Counter(), Counter(), set(), set()
    reserved, shards, reasons, sources = set(), Counter(), Counter(), Counter()
    rows = 0
    for idx, r in enumerate(records):
        rows += 1
        name, location = r["id"].rsplit(":", 1)
        if offsets[name] + int(location) != idx:
            raise ValueError("Changed original source order")
        group, history = r["group_id"], r["input_sequence_sha256"]
        if group in held or r["reason"].startswith("evaluation:"):
            if history:
                reserved.add(history)
        if idx not in selected:
            continue
        if (selected[idx] != group or group in held or not history
                or (r["reason"], r["split"]) not in
                (("included", "train"), ("duplicate-input-sequence", None))):
            raise ValueError("Unapproved row or source family")
        histories[history] += 1
        families[group] += 1
        raw_prompts.add(r["prompt_sha256"])
        raw_conversations.add(r["conversation_sha256"])
        shards[name.rsplit("/", 1)[-1]] += 1
        reasons[r["reason"]] += 1
        sources[r["source"]] += 1
    if rows != n or sum(shards.values()) != len(selected):
        raise ValueError("Incomplete source inventory")
    overlap = len(reserved.intersection(histories))
    if overlap:
        raise ValueError(f"{overlap} normalized input histories also occur in protected rows")
    return dict(rows=len(selected), families=len(families), normalized_histories=len(histories),
                first_prompt_strings=len(raw_prompts), original_conversations=len(raw_conversations),
                extras=len(selected) - len(histories),
                repeated_histories=sum(freq > 1 for freq in histories.values()),
                largest_history_multiplicity=max(histories.values()),
                largest_family=max(families.values()), protected_families=len(held),
                protected_family_overlap=len(held.intersection(families)),
                protected_history_overlap=overlap, by_source=dict(sources),
                by_shard=dict(shards), disposition=dict(reasons))


def audit(root, base, ref):
    import pyarrow.parquet as pq

    inputs, approved = base / "inputs", base / "approved"
    grouped, local = root / "data/grouped-final", root / "data/local-round1"
    records = grouped / "disposition.jsonl.gz"
    for path, expected in [(inputs / "manifest.json", MANIFEST_SHA256), (records, DISPOSITION),
                           (ref / "manifest.json", LEDGER), (local / "manifest.json", DATA_SHA)]:
        if sha_file(path) != expected:
            raise ValueError(f"Mismatch in {path.name}")
    inv, original, split = (read(folder / "manifest.json") for folder in (inputs, ref, local))
    if (inv["source"] != read(approved / "manifest.json")
            or sha_file(grouped / "manifest.json") != split["core"]["corpus_manifest_sha256"]
            or sha_file(inputs / "index-4096.npy") != inv["files"]["index-4096.npy"]
            or sha_file(ref / "membership.parquet") != original["membership_sha256"]
            or original["original_sha256"] != list(SHARDS)):
        raise ValueError("Training index, source membership or grouped split changed")
    for name, expected in inv["source"]["files"].items():
        if sha_file(approved / name) != expected:
            raise ValueError(f"Changed approved source file {name}")
    for i, h in enumerate(SHARDS):
        name = f"data/train-{i:05d}-of-00006.parquet"
        if (f"{REVISION}/{name}" not in original["source_offsets"]
                or sha_file(root / "data/raw/open-perfectblend" / name) != h):
            raise ValueError(f"Changed Open-PerfectBlend shard {i}")
    for name, spec in original["public"]["files"].items():
        verify_file(ref / name, spec)
    held, _, _ = held_out(root, read(grouped / "manifest.json"), split)
    table = pq.read_table(approved / "groups.parquet")
    groups = dict(zip(table["id"].to_pylist(), table["group"].to_pylist(), strict=True))
    member = pq.read_table(ref / "membership.parquet")
    ids = member["source_id"].to_numpy()
    index = np.load(inputs / "index-4096.npy", allow_pickle=False)
    keep = index[:, 2]
    if (len(groups) != len(table) or not np.array_equal(ids, np.arange(EXPECTED_ROWS))
            or len(keep) != ROWS or np.unique(keep).size != ROWS
            or not member["train"].to_numpy()[keep].all()
            or not np.array_equal(member["public_row"].to_numpy()[keep] < 0, index[:, 4])):
        raise ValueError("Unexpected training IDs or fallback assignment")
    selected = {int(i): groups[int(i)] for i in keep}
    with gzip.open(records, "rb") as f:
        result = summarize(map(json.loads, f), original["source_offsets"], selected, held, EXPECTED_ROWS)
    counts = Counter(map(int, member["public_shard"].to_numpy()[keep]))
    result.update(by_response_shard=dict(counts), generation_model_revision=original["model_revision"])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "base", "reference"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(audit(a.root, a.base, a.reference), indent=2, sort_keys=True))
