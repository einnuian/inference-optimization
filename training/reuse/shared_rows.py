"""Verify shared Qwen training shards and expose one supervised reply per row."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import re

from ..corpus_sources import sha_file

FORMAT = "hpml-shared-replies-v1"
MAX_LENGTH = 3072
VOCAB_SIZE = 151936
TEXT = ("id", "conversation_id", "group_id", "source", "origin", "origin_shard")
TOKENS = ("prompt_ids", "completion_ids")
COLUMNS = [*TEXT, "turn_index", "origin_row", *TOKENS]


def _shards(folder: Path, manifest: dict):
    files = manifest.get("files")
    if (manifest.get("format") != FORMAT or manifest.get("max_length") != MAX_LENGTH
            or not re.fullmatch(r"[0-9a-f]{40}", str(manifest.get("tokenizer_revision")))
            or type(manifest.get("train_replies")) is not int or not isinstance(files, dict) or not files):
        raise ValueError("Invalid shared reply manifest")
    paths = []
    for name, item in sorted(files.items()):
        path = folder / name
        if (path.name != name or path.suffix != ".parquet" or path.is_symlink()
                or type(item.get("replies")) is not int or item["replies"] <= 0):
            raise ValueError(f"Invalid shard entry: {name}")
        if sha_file(path) != item.get("sha256"):
            raise ValueError(f"Shard checksum changed: {name}")
        paths.append((path, item["replies"]))
    if sum(n for _, n in paths) != manifest["train_replies"]:
        raise ValueError("Manifest reply counts disagree")
    return paths


def _check_batch(batch, ids, prompts):
    import pyarrow as pa
    import pyarrow.compute as pc

    for name in COLUMNS:
        if batch.column(name).null_count:
            raise ValueError(f"Null values in {name}")
    for name in TEXT:
        col = batch.column(name)
        if (not (pa.types.is_string(col.type) or pa.types.is_large_string(col.type))
                or pc.min(pc.utf8_length(col)).as_py() == 0):
            raise ValueError(f"Invalid {name}")
    for name, minimum in (("turn_index", 1), ("origin_row", 0)):
        col = batch.column(name)
        if not pa.types.is_integer(col.type) or pc.min(col).as_py() < minimum:
            raise ValueError(f"Invalid {name}")
    lengths = []
    for name in TOKENS:
        col = batch.column(name)
        if not pa.types.is_list(col.type) or col.type.value_type != pa.int32():
            raise ValueError(f"Expected a list of int32 tokens in {name}")
        sizes = pc.list_value_length(col)
        if pc.min(sizes).as_py() == 0:
            raise ValueError(f"Empty {name}")
        lengths.append(sizes)
        flat = pc.list_flatten(col)
        span = pc.min_max(flat).as_py()
        if flat.null_count or span["min"] < 0 or span["max"] >= VOCAB_SIZE:
            raise ValueError(f"Invalid Qwen tokens in {name}")
    if pc.max(pc.add(*lengths)).as_py() > MAX_LENGTH:
        raise ValueError("Prompt and reply exceed the length limit")

    # Hash prompt slices directly from Arrow so the audit can skip Python token lists.
    col = batch.column("prompt_ids")
    values = col.values
    data = memoryview(values.buffers()[1]).cast("B")[4 * values.offset:]
    offsets = col.offsets.to_pylist()
    for uid, begin, end in zip(batch.column("id").to_pylist(), offsets, offsets[1:]):
        if uid in ids:
            raise ValueError("Duplicate reply ID")
        ids.add(uid)
        key = sha256(data[4 * begin:4 * end]).digest()
        if key in prompts:
            raise ValueError("Duplicate prompt")
        prompts.add(key)


def _batches(folder, manifest):
    import pyarrow.parquet as pq

    ids, prompts = set(), set()
    for path, expected in _shards(folder, manifest):
        with pq.ParquetFile(path) as shard:
            if shard.metadata.num_rows != expected:
                raise ValueError(f"Reply count changed: {path.name}")
            if not set(COLUMNS).issubset(shard.schema_arrow.names):
                raise ValueError(f"Missing columns: {path.name}")
            count = 0
            for batch in shard.iter_batches(batch_size=1024, columns=COLUMNS):
                _check_batch(batch, ids, prompts)
                count += batch.num_rows
                yield batch
            if count != expected:
                raise ValueError(f"Incomplete shard: {path.name}")


def verify(folder: Path, manifest: dict) -> dict:
    """Check every row independently and count the tokens that each reply uses."""
    result = dict(train_replies=0, shards=len(manifest.get("files", {})), prompt_tokens=0, completion_tokens=0)
    for batch in _batches(folder, manifest):
        result["train_replies"] += batch.num_rows
        result["prompt_tokens"] += len(batch.column("prompt_ids").flatten())
        result["completion_tokens"] += len(batch.column("completion_ids").flatten())
    return result


def iter_replies(folder: Path, manifest: dict):
    """Check all shard hashes before yielding replies in filename and row order."""
    for batch in _batches(folder, manifest):
        for row in batch.to_pylist():
            row["assistant_loss_mask"] = [0] * len(row["prompt_ids"]) + [1] * len(row["completion_ids"])
            row["tokenizer_revision"] = manifest["tokenizer_revision"]
            yield row
