"""Verify NVIDIA's resolved raw-format SPEED-Bench rows against the original v1.1 IDs."""
from itertools import zip_longest
import hashlib
import json
from pathlib import Path

if __package__:
    from .corpus_sources import rows_from, sha_file
else:
    from corpus_sources import rows_from, sha_file

REVISION = "fa4e669bee2a4393c56aa8ed05a7c667897f9590"
MASK = "FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE USING SPECDEC_BENCH"
CONFIGS = {
    "qualitative": (880, "bb5ddc59123d0d3aebfb5bd70654dd6b56dde00a44b27153f408616073d08afb"),
    "throughput_1k": (1536, "b640ea43f2c05696440aa77a08aab43056efab5527924ad8e9909aa28d29677d"),
    "throughput_2k": (1536, "a959e443b771fea400b631f78e7fdc1721a5f0639f3137f7dbe38893b3d7f2e7"),
    "throughput_8k": (1536, "ffd5542634aad89bbf9ff54a4e3040952e509ffa35ef93abdb3bd94be987327a"),
    "throughput_16k": (1536, "31415b28401839ce66005f5553bbf66c833b5f2ced9b3504cd311e12c3de6740"),
}


def add_config(index, config, originals, resolved):
    seen = set()
    ids, turns, masked = hashlib.sha256(), 0, 0
    for orig, result in zip_longest(originals, resolved):
        if orig is None or result is None:
            raise ValueError(f"SPEED {config} row counts differ")
        key = orig["question_id"]
        if key in seen or not all(result.get(k) == orig.get(k) for k in ("question_id", "source", "src_id", "category", "sub_category")):
            raise ValueError(f"SPEED {config} identity mismatch or duplicate: {key}")
        seen.add(key)
        ids.update((json.dumps([key, orig["source"], orig["src_id"]], ensure_ascii=False) + "\n").encode())
        messages = result["messages"]
        if not messages:
            raise ValueError(f"Missing SPEED {config}/{key} turns")
        original_masked = any(MASK in v for v in orig["turns"])
        masked += int(original_masked)
        if not original_masked and orig["turns"] != [m["content"] for m in messages]:
            raise ValueError(f"Changed unmasked SPEED {config}/{key} content")
        for i, message in enumerate(messages):
            text = message["content"]
            if message["role"] != "user" or not text.strip() or MASK in text:
                raise ValueError(f"Unresolved SPEED {config}/{key}/{i}")
            index.add(text, f"SPEED/{config}/{key}/{i}")
            turns += 1
    return dict(rows=len(seen), turns=turns, original_masked_rows=masked, source_ids_sha256=ids.hexdigest())


def index_speed(index, directory):
    from huggingface_hub import hf_hub_download
    coverage = []
    for config, (expected, raw_sha) in CONFIGS.items():
        filename = f"{config}/test-00000-of-00001.parquet"
        raw = Path(hf_hub_download(repo_id="nvidia/SPEED-Bench", repo_type="dataset", revision=REVISION,
                                  filename=filename))
        if sha_file(raw) != raw_sha:
            raise ValueError(f"Pinned SPEED parquet checksum failed: {config}")
        resolved = directory / f"{config}.jsonl"
        counts = add_config(index, config, rows_from(raw), rows_from(resolved))
        if counts["rows"] != expected:
            raise ValueError(f"Expected {expected} SPEED {config} rows; found {counts['rows']}")
        coverage.append(dict(name=resolved.name, kind="speed", benchmark="SPEED-Bench", revision=REVISION,
                             raw_sha256=raw_sha, sha256=sha_file(resolved), **counts))
    return coverage
