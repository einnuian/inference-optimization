"""Restore repeated training prompts and cover omitted source IDs from existing replies."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..acquire_released import verify_file
from ..corpus_sources import sha_file, SHARDS
from .shared_reference import fingerprint, read, PIN

LEDGER = "5914f5e7c22cefc4be17034012c410fe4bd9e0afe00e37f3690fd3f9c4f270f3"


def approval(dispositions, offsets, train, n, protected):
    """Assign related copies to the original approved family before restoring repetition."""
    labels, candidates, banned = {}, {}, set(protected)
    size = 0
    for i, r in enumerate(dispositions):
        size += 1
        name, row = r["id"].rsplit(":", 1)
        if offsets[name] + int(row) != i:
            raise ValueError("Source row order changed")
        reason = r["reason"].split(":")[0]
        key = r["input_sequence_sha256"]
        if reason == "included":
            if key in labels:
                raise ValueError("Ambiguous grouped source")
            labels[key] = r["group_id"]
            if r["split"] != "train":
                banned.add(r["group_id"])
        if train[i] and reason in {"duplicate-input-sequence", "included"}:
            candidates[i] = (key, r["group_id"])
    result = {}
    for i, (key, group) in candidates.items():
        original = labels[key]
        if group in banned or original in banned:
            continue
        if original != group:
            raise ValueError("Identical user messages cross source families")
        result[i] = original
    if len(train) != size or sum(int(n[idx]) for idx in result) == 0:
        raise ValueError("Incomplete training split")
    return result


def restore(root, expected, destination):
    """Match every turn, including the earlier answers in a multi-turn gap."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    pins = read(PIN.with_name("public_greedy.json"))
    originals = {}
    offset = 0
    for i, h in enumerate(SHARDS):
        path = root / "data/raw/open-perfectblend/data" / f"train-{i:05d}-of-00006.parquet"
        if sha_file(path) != h:
            raise ValueError("Raw Open-PerfectBlend changed")
        with pq.ParquetFile(path) as shard:
            for b in shard.iter_batches(batch_size=1024, columns=["conversations"]):
                for j in range(b.num_rows):
                    if offset + j in expected:
                        messages = b.column(0)[j].as_py()
                        originals[offset + j] = fingerprint([t["value"] for t in messages if t["from"] == "human"])
                offset += b.num_rows
    found = {}
    with TemporaryDirectory(dir=destination.parent) as temp:
        def fetch(item):
            filename, spec = item
            file = Path(hf_hub_download(pins["id"], filename, revision=pins["revision"],
                                        repo_type="dataset", cache_dir=temp, token=False))
            verify_file(file, spec)
            return file
        with ThreadPoolExecutor(max_workers=2) as pool:
            for path in pool.map(fetch, sorted(pins["files"].items())):
                with pq.ParquetFile(path) as f:
                    for b in f.iter_batches(batch_size=512, columns=["id", "status", "conversations"]):
                        for j, key in enumerate(b.column("id").to_pylist()):
                            idx = int(str(key).split("_")[-1])
                            if idx not in expected:
                                continue
                            turns = b.column("conversations")[j].as_py()
                            if (idx in found or b.column("status")[j].as_py() != "success"
                                    or len(turns) != 2 * expected[idx]
                                    or any(m["role"] != ("user", "assistant")[k % 2] for k, m in enumerate(turns))
                                    or fingerprint([m["content"] for m in turns[::2]]) != originals[idx]):
                                raise ValueError(f"Unverified fallback ID {idx}")
                            found[idx] = turns
    if found.keys() != expected.keys():
        raise ValueError("Archive misses required user turns")
    with destination.open("x") as stream:
        for idx in sorted(found):
            print(json.dumps(dict(id=idx, conversations=found[idx])), file=stream)
    return pins


def main():
    import pyarrow.parquet as pq
    import pyarrow as pa
    from .train import DATA_SHA

    p = argparse.ArgumentParser()
    for arg in ("root", "base", "source"):
        p.add_argument("--" + arg, type=Path, required=True)
    args = p.parse_args()
    root, base, ref = args.root, args.base, args.source / "reference"
    if sha_file(ref / "manifest.json") != LEDGER:
        raise ValueError("Reference snapshot changed")
    inv = read(ref / "manifest.json")
    ledger = read(ref / "reply-counts.json")
    public = inv["public"]
    if public != read(PIN) or sha_file(ref / "membership.parquet") != inv["membership_sha256"]:
        raise ValueError("Wrong public revision")
    for name, spec in public["files"].items():
        verify_file(ref / name, spec)
    table = pq.read_table(ref / "membership.parquet")
    train, n, loc = [table.column(k).to_numpy() for k in ("train", "replies", "public_row")]
    local = root / "data/local-round1"
    valid = local / "validation-selection.jsonl"
    if sha_file(local / "manifest.json") != DATA_SHA:
        raise ValueError("Local split changed")
    frozen = read(local / "manifest.json")
    if sha_file(valid) != frozen["files"][valid.name]:
        raise ValueError("Local validation has changed")
    with valid.open() as f:
        protected = {r["group_id"] for r in map(json.loads, f)}
    original = root / "data/grouped-final"
    audit = original / "disposition.jsonl.gz"
    if (sha_file(audit) != ledger["disposition_sha256"]
            or sha_file(original / "manifest.json") != frozen["core"]["corpus_manifest_sha256"]):
        raise ValueError("Source assignments changed")
    with gzip.open(audit, "rb") as f:
        allowed = approval(map(json.loads, f), inv["source_offsets"], train, n, protected)
    expected = {int(i): int(n[i]) for i in (train & (loc < 0)).nonzero()[0]}
    selected = sum(int(n[k]) for k in allowed)
    print("Selected before answer screening", len(allowed), selected, "missing", sum(expected.values()))
    stage = base / "approved.pending"
    stage.mkdir(exist_ok=True)
    index = stage / "groups.parquet"
    pq.write_table(pa.table(dict(id=list(allowed), group=list(allowed.values()))), index, compression="zstd")
    extra = stage / "fallback.jsonl"
    greedy = restore(root, expected, extra)
    metadata = dict(reference=LEDGER, requested=int(n[train].sum()), approved=selected,
                    fallback_before_filters=sum(expected.values()), fallback_id=greedy["id"],
                    fallback_revision=greedy["revision"], local=DATA_SHA,
                    files={v.name: sha_file(v) for v in (index, extra)})
    print(metadata)
    (stage / "manifest.json").write_text(json.dumps(metadata, indent=2))
    stage.rename(base / "approved")


if __name__ == "__main__":
    main()
