"""Bind regenerated answers to the exact source prompts used by DeepSpec."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import os

from ..acquire_released import verify_file
from ..corpus_sources import EXPECTED_ROWS, REVISION, SHARDS, sha_file
from .reply_scale import training_mask

PIN = Path(__file__).with_name("public_sampled.json")
DROPPED = "45dd58388f08502ba42faf39317b17f998d2bc5f19f8e2c9f6d9583d242ba0b7"
PUBLIC_REPLIES = 1_883_354


def read(path):
    return json.loads(path.read_text())


def fingerprint(users):
    """Hash the original ordered user messages including all whitespace and boundaries."""
    return sha256(json.dumps(users, ensure_ascii=False, separators=(",", ":")).encode()).digest()


def original_index(root):
    import pyarrow.parquet as pq

    fingerprints, counts, offsets = [], [], {}
    for i, checksum in enumerate(SHARDS):
        name = f"data/train-{i:05d}-of-00006.parquet"
        path = root / "data/raw/open-perfectblend" / name
        if sha_file(path) != checksum:
            raise ValueError("Raw source changed")
        offsets[f"{REVISION}/{name}"] = len(counts)
        with pq.ParquetFile(path) as f:
            for b in f.iter_batches(batch_size=1024, columns=["conversations"]):
                for turns in b.column(0).to_pylist():
                    users = [m["value"] for m in turns if m["from"] == "human"]
                    fingerprints.append(fingerprint(users))
                    counts.append(len(users))
        print("Indexed source", name, len(counts))
    if len(counts) != EXPECTED_ROWS or min(counts) < 1:
        raise ValueError("Unexpected Open-PerfectBlend source distribution")
    return fingerprints, counts, offsets


def check_conversation(row, expected):
    messages = row["conversations"]
    n = len(messages) // 2
    if not n or len(messages) % 2 or any(
            m["role"] != ("user", "assistant")[j % 2] or not isinstance(m["content"], str)
            for j, m in enumerate(messages)):
        raise ValueError(f"Invalid public message roles in {row['id']}")
    if fingerprint([m["content"] for m in messages[::2]]) != expected:
        raise ValueError(f"Public user messages disagree with the source at {row['id']}")
    stats = row["assistant_token_stats"]
    counts = stats["assistant_turn_tokens"]
    if n != stats["assistant_turn_count"] or n != len(counts) or sum(counts) != stats["assistant_total_tokens"]:
        raise ValueError(f"Turn inventory mismatch in {row['id']}")
    return n


def omitted_ids(cache, pins):
    from huggingface_hub import hf_hub_download
    path = Path(hf_hub_download(pins["id"], "dropped_ids.jsonl", revision=pins["revision"],
                                repo_type="dataset", cache_dir=cache, token=False))
    if sha_file(path) != DROPPED:
        raise ValueError("Public exclusions changed")
    excluded = {}
    for row in map(json.loads, path.read_text().splitlines()):
        idx = row["id"]
        if type(idx) is not int or not 0 <= idx < EXPECTED_ROWS or idx in excluded:
            raise ValueError("Invalid or duplicate exclusion ID")
        excluded[idx] = row["reason"]
    if len(excluded) != 863:
        raise ValueError("Incorrect exclusion count")
    return excluded


def prepare(root, base):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    scratch = base / "scratch"
    stage = base / "reference.pending"
    stage.mkdir(mode=0o700, exist_ok=True)
    pins = read(PIN)
    paths = read(scratch / "staged.json")
    scale = read(scratch / "scale.json")
    if set(paths) != set(pins["files"]) or scale["revision"] != REVISION:
        raise ValueError("Incomplete download or incorrect source revision")
    missing = omitted_ids(scratch / "cache", pins)
    expected, counts, offsets = original_index(root)
    mask = training_mask(len(counts))
    requested = np.asarray(counts, dtype=np.int32)
    if (scale["train_reply_requests"] != int(requested[mask].sum())
            or scale["total_reply_requests"] != int(requested.sum())):
        raise ValueError("DeepSpec split changed")
    locations = np.full(len(counts), -1, dtype=np.int32)
    shards = np.full(len(counts), -1, dtype=np.int16)
    checked = {}
    for i, (name, info) in enumerate(sorted(pins["files"].items())):
        src = Path(paths[name]).resolve(strict=True)
        verify_file(src, info)
        dest = stage / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            os.link(src, dest)
        verify_file(dest, info)
        replies = rows = train = 0
        with pq.ParquetFile(dest) as shard:
            for batch in shard.iter_batches(batch_size=512):
                for row in batch.to_pylist():
                    idx = row["id"]
                    if type(idx) is not int or not 0 <= idx < len(counts) or locations[idx] != -1:
                        raise ValueError(f"Unexpected or repeated ID: {idx}")
                    n = check_conversation(row, expected[idx])
                    if n != counts[idx]:
                        raise ValueError("Reply count disagrees with source")
                    replies += n
                    if mask[idx]:
                        train += n
                    locations[idx], shards[idx] = rows, i
                    rows += 1
        checked[name] = dict(rows=rows, replies=replies, train_replies=train)
        print("Matched public shard", name, checked[name])
    if set(np.flatnonzero(locations < 0)) != set(missing):
        raise ValueError("Missing IDs disagree with public exclusions")
    if sum(v["replies"] for v in checked.values()) != PUBLIC_REPLIES:
        raise ValueError("Wrong public reply count")
    reasons = Counter()
    for idx, reason in missing.items():
        if mask[idx]:
            reasons[reason] += counts[idx]
    train_replies = sum(v["train_replies"] for v in checked.values())
    if train_replies + sum(reasons.values()) != scale["train_reply_requests"]:
        raise ValueError("Inconsistent train reply counts")
    index = stage / "membership.parquet"
    pq.write_table(pa.table(dict(source_id=np.arange(len(counts), dtype=np.int32), train=mask,
                                 replies=requested, public_shard=shards, public_row=locations)),
                   index, compression="zstd")
    result = dict(format="hpml-reference-v1", scale=scale, public=pins, verified=checked,
                  dropped_sha256=DROPPED, missing_training_replies=dict(reasons),
                  public_replies=PUBLIC_REPLIES, reference_training_replies=train_replies,
                  membership_sha256=sha_file(index), source_offsets=offsets, original_sha256=list(SHARDS),
                  model="Qwen/Qwen3-8B", thinking=False, temperature=0.6, top_p=0.95,
                  model_revision=None, license_tag="other")
    (stage / "manifest.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    stage.rename(base / "reference")
    print("Training replies", train_replies, "omitted by source", dict(reasons))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    args = p.parse_args()
    prepare(args.root, args.base)
