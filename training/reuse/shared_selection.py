"""Restrict the sampled archive to verified HPML training families and protected splits."""
from __future__ import annotations

from array import array
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from ..corpus_sources import EXPECTED_ROWS, sha_file
from .shared_reference import PIN, fingerprint, read


def token_key(tokens):
    data = array("i", tokens)
    if data.itemsize != 4:
        raise ValueError("This platform requires an explicit int32 token type")
    if sys.byteorder != "little":
        data.byteswap()
    return sha256(data.tobytes()).digest()


def checked(folder, manifest, name):
    path = folder / name
    if sha_file(path) != manifest["files"][name]:
        raise ValueError(f"Unexpected file checksum for {path}")
    with path.open("rb") as stream:
        for raw in stream:
            yield json.loads(raw)


def held_out(root, corpus, local):
    """Preserve every original held-out split even when older local runs reassigned groups."""
    assigned = set()
    ids = set()
    for split in ("validation-selection", "validation-calibration", "test"):
        for r in checked(root / "data/grouped-final", corpus, split + ".jsonl"):
            if r["split"] != split.replace("-", "_"):
                raise ValueError("Incorrect grouped evaluation split")
            assigned.add(r["group_id"])
            ids.add(r["conversation_id"])
    prompts = set()
    for r in checked(root / "data/local-round1", local, "validation-selection.jsonl"):
        assigned.add(r["group_id"])
        ids.add(r["conversation_id"])
        prompts.add(token_key(r["prompt_ids"]))
    if not (assigned and ids and prompts):
        raise ValueError("Incomplete held-out evaluation data")
    return assigned, ids, prompts


def group_membership(folder, corpus, offsets, membership, held, n=EXPECTED_ROWS):
    """Keep all previously approved training groups inside the 95% reference partition."""
    groups, ids, _ = held
    eligible = {}
    counts = Counter()
    seen = set()
    for r in checked(folder, corpus, "train-full.jsonl"):
        uid, group = r["conversation_id"], r["group_id"]
        shard, row = uid.rsplit(":", 1)
        idx = offsets[shard] + int(row)
        if r["split"] != "train" or r["id"] != uid or not 0 <= idx < n or idx in seen:
            raise ValueError("Invalid source locator in the frozen training file")
        seen.add(idx)
        train, replies, public_shard, public_row = (int(col[idx]) for col in membership)
        if not train:
            continue
        counts["grouped_requests"] += replies
        if group in groups or uid in ids:
            counts["reserved_local"] += replies
            continue
        if public_row < 0:
            counts["unavailable_in_grouped"] += replies
            continue
        messages = [m["value"] for m in r["original_conversations"] if m["from"] in ("user", "human")]
        if len(messages) != replies:
            raise ValueError(f"Turn count changed at {uid}")
        eligible[idx] = (uid, group, r["source"], fingerprint(messages), public_shard, public_row)
        counts["before_reply_checks"] += replies
    if not eligible or len(seen) != corpus["split_rows"]["train"]:
        raise ValueError("Training source coverage changed")
    return eligible, counts


def inputs(root: Path, base: Path):
    import numpy as np
    import pyarrow.parquet as pq
    from .train import DATA_SHA

    reference = base / "reference"
    inventory = read(reference / "manifest.json")
    index = reference / "membership.parquet"
    if sha_file(index) != inventory["membership_sha256"] or inventory["public"] != read(PIN):
        raise ValueError("Reference membership or source pins changed")
    table = pq.read_table(index, use_threads=False)
    if not np.array_equal(table.column("source_id").to_numpy(), np.arange(EXPECTED_ROWS)):
        raise ValueError("Unexpected input ID order")
    membership = [table.column(k).to_numpy() for k in ("train", "replies", "public_shard", "public_row")]
    local = root / "data/local-round1/manifest.json"
    folder = root / "data/grouped-final"
    if sha_file(local) != DATA_SHA:
        raise ValueError("Local training split changed")
    frozen = read(local)
    core = frozen["core"]
    if sha_file(folder / "manifest.json") != core["corpus_manifest_sha256"]:
        raise ValueError("Grouped training split changed")
    corpus = read(folder / "manifest.json")
    if corpus["coverage_status"] != "registered-native-protocol":
        raise ValueError("Benchmark coverage changed")
    held = held_out(root, corpus, frozen)
    eligible, counts = group_membership(folder, corpus, inventory["source_offsets"], membership, held)
    counts["outside_grouped_training"] = inventory["scale"]["train_reply_requests"] - counts["grouped_requests"]
    print("Joined verified source assignments", dict(counts))
    return inventory, core, corpus, held, eligible, counts
