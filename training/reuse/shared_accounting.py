"""Reconcile the public and grouped splits in units of requested Qwen replies."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

from ..corpus_sources import sha_file
from .shared_reference import read


def summarize(dispositions, offsets, member, source_counts):
    """Count missing replies first so each available reply has one disposition."""
    counts, raw, missing = Counter(), Counter(), Counter()
    train, replies, present = member
    for i, row in enumerate(dispositions):
        shard, offset = row["id"].rsplit(":", 1)
        if offsets[shard] + int(offset) != i:
            raise ValueError("Source order changed")
        reason = row["reason"].split(":", 1)[0]
        raw[reason] += 1
        if not train[i]:
            continue
        key = row["split"] if reason == "included" else reason
        if not key:
            raise ValueError("Missing original assignment")
        target = counts if present[i] else missing
        target[key] += int(replies[i])
    if dict(raw) != source_counts or sum(raw.values()) != len(train):
        raise ValueError("Grouped input coverage changed")
    return dict(available=dict(counts), unavailable=dict(missing))


def reconcile(root, base):
    import pyarrow.parquet as pq
    from .train import DATA_SHA

    ref = base / "reference"
    inventory = read(ref / "manifest.json")
    local = root / "data/local-round1/manifest.json"
    original = root / "data/grouped-final"
    if sha_file(local) != DATA_SHA or sha_file(original / "manifest.json") != read(local)["core"]["corpus_manifest_sha256"]:
        raise ValueError("Frozen study changed")
    corpus = read(original / "manifest.json")
    membership = ref / "membership.parquet"
    if sha_file(membership) != inventory["membership_sha256"]:
        raise ValueError("Unexpected public membership file")
    table = pq.read_table(membership)
    columns = (table.column("train").to_numpy(), table.column("replies").to_numpy(),
               table.column("public_row").to_numpy() >= 0)
    file = original / "disposition.jsonl.gz"
    with gzip.open(file, "rb") as stream:
        result = summarize(map(json.loads, stream), inventory["source_offsets"], columns, corpus["dispositions"])
    if (sum(result["available"].values()) != inventory["reference_training_replies"]
            or sum(result["unavailable"].values()) != sum(inventory["missing_training_replies"].values())):
        raise ValueError("Reference counts changed")
    result.update(reference_sha256=sha_file(ref / "manifest.json"), disposition_sha256=sha_file(file),
                  grouped_sha256=sha_file(original / "manifest.json"))
    report = json.dumps(result, indent=2, sort_keys=True) + "\n"
    print(report)
    with (ref / "reply-counts.json").open("x") as out:
        out.write(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    args = p.parse_args()
    reconcile(args.root, args.base)
