"""Construct one Qwen token stream with a row index for each native context limit."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import multiprocessing as mp
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np

from ..acquire_released import verify_file
from ..corpus_sources import sha_file
from ..native_export_contract import TARGET
from .l40s_inputs import LEDGER
from .shared_selection import held_out
from .shared_reference import read

PARSER = "e08f679809ca95f6ab7b0d37a8b86d471749276bb05f809619c2b650388fa219"
LIMITS = (3072, 4096, 8192)
STATE = None


def encode(record, tokenizer, parse):
    messages = record["conversations"]
    if any(not m["content"].strip() or any(s in m["content"] for s in
           ("<think>", "</think>", "<|im_start|>", "<|im_end|>", "<|endoftext|>")) for m in messages):
        return None
    result = parse(record, tokenizer, "qwen", max(LIMITS))
    ids, mask = result["input_ids"].numpy(), result["loss_mask"].numpy()
    return np.where(mask, -1 - ids, ids).astype("<i4")


def samples(path, group):
    if group is None:
        with path.open() as f:
            yield from map(json.loads, f)
    else:
        import pyarrow.parquet as pq
        with pq.ParquetFile(path) as f:
            for b in f.iter_batches(batch_size=256, row_groups=[group],
                                    columns=["id", "conversations"], use_threads=False):
                yield from b.to_pylist()


def worker(item):
    no, path, group = item
    tmp, groups, tok, parse, screen = STATE
    blocked, totals, rows = set(), Counter(), []
    with (tmp / str(no)).open("xb") as out:
        for row in samples(path, group):
            idx = row["id"]
            if idx not in groups:
                continue
            messages = row["conversations"]
            totals["replies"] += len(messages) // 2
            if any(screen.hit(m["content"]) for m in messages):
                blocked.add(groups[idx])
                continue
            data = encode(row, tok, parse)
            if data is None:
                totals["invalid"] += len(messages) // 2
                continue
            rows.append((idx, out.tell() // 4, len(data)))
            out.write(data.tobytes())
    return no, rows, totals, blocked


def eligible(data):
    mask = data < 0
    if mask.sum() < 14 or not (mask[1:] & mask[:-1]).any():
        return 0
    return int(mask[0]) + int((mask[1:] & ~mask[:-1]).sum())


def assemble(tmp, results, groups, fallback, destination, expected):
    # Remove every member of overlapping families before counting vocabulary tokens.
    blocked = set().union(*(result[3] for result in results))
    totals = sum((result[2] for result in results), Counter())
    if totals["replies"] != expected:
        raise ValueError("The answer inventory changed")
    by_limit = {cap: [] for cap in LIMITS}
    freq = np.zeros(151936, dtype=np.int64)
    stream = destination / "tokens.bin"
    with stream.open("xb") as out:
        for no, rows, _, _ in sorted(results):
            if not rows:
                continue
            data = np.memmap(tmp / str(no), mode="r", dtype="<i4")
            for idx, start, length in rows:
                if groups[idx] in blocked:
                    continue
                record = data[start:start + length]
                if len(record) != length:
                    raise ValueError("Truncated token file")
                if not eligible(record):
                    continue
                offset = out.tell() // 4
                out.write(record.tobytes())
                np.add.at(freq, -record[record < 0] - 1, 1)
                for cap in LIMITS:
                    replies = eligible(record[:cap])
                    if replies:
                        by_limit[cap].append((offset, min(length, cap), idx, replies, idx in fallback))
            del data
    np.save(destination / "counts.npy", freq)
    summary = {}
    for cap, rows in by_limit.items():
        a = np.asarray(rows, dtype=np.int64)
        if not rows or np.unique(a[:, 2]).size != len(rows):
            raise ValueError("Empty or repeated source IDs")
        np.save(destination / f"index-{cap}.npy", a)
        summary[str(cap)] = dict(conversations=len(rows), replies=int(a[:, 3].sum()),
                                 fallback_replies=int(a[:, 3] @ a[:, 4]), tokens=int(a[:, 1].sum()))
    return dict(limits=summary, screened=dict(totals), blocked_groups=len(blocked),
                files={p.name: sha_file(p) for p in sorted(destination.iterdir())})


def main():
    global STATE
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    from .shared_screen import build_screen
    from .train import DATA_SHA

    p = argparse.ArgumentParser()
    for arg in ("root", "base", "source"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--workers", type=int, required=True)
    args = p.parse_args()
    root, base, ref = args.root, args.base, args.source / "reference"
    approved = base / "approved"
    receipt = read(approved / "manifest.json")
    parser = root / "sources/deepspec/deepspec/data/parser.py"
    if (sha_file(parser) != PARSER or receipt["reference"] != LEDGER
            or sha_file(ref / "manifest.json") != LEDGER or receipt["local"] != DATA_SHA
            or any(sha_file(approved / name) != h for name, h in receipt["files"].items())):
        raise ValueError("The parser or data changed")
    parse = runpy.run_path(str(parser))["preprocess_record"]
    records = pq.read_table(approved / "groups.parquet", use_threads=False)
    groups = dict(zip(records["id"].to_pylist(), records["group"].to_pylist()))
    del records
    local = root / "data/local-round1/manifest.json"
    frozen = read(local)
    core = frozen["core"]
    corpus = root / "data/grouped-final/manifest.json"
    if sha_file(local) != DATA_SHA or sha_file(corpus) != core["corpus_manifest_sha256"]:
        raise ValueError("Data split changed")
    held, _, _ = held_out(root, read(corpus), frozen)
    if not held.isdisjoint(groups.values()):
        raise ValueError("A reserved group entered the training split")
    snap = read(root / "teacher-snapshot.json")
    path = Path(snap["path"])
    if (snap["revision"] != TARGET or path.name != TARGET
            or any(sha_file(path / f) != h for f, h in core["tokenizer_files"].items())):
        raise ValueError("Qwen snapshot changed")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if tok.truncation_side != "right":
        raise ValueError("The tokenizer must retain the left prefix")
    screen, coverage = build_screen(root, read(corpus), tok)
    print("Verified training membership and evaluation groups", len(groups), coverage)
    extra = approved / "fallback.jsonl"
    with extra.open() as f:
        fallback = {row["id"] for row in map(json.loads, f)}
    work = [(0, extra, None)]
    for name, spec in sorted(read(ref / "manifest.json")["public"]["files"].items()):
        verify_file(ref / name, spec)
        with pq.ParquetFile(ref / name) as part:
            for group in range(part.num_row_groups):
                work.append((len(work), ref / name, group))
    with TemporaryDirectory(dir=base, prefix="tokenize-") as d:
        tmp = Path(d)
        STATE = tmp, groups, tok, parse, screen
        gc.collect()
        gc.freeze()
        results = []
        try:
            with mp.get_context("fork").Pool(args.workers) as pool:
                for result in pool.imap_unordered(worker, work, chunksize=1):
                    results.append(result)
                    if len(results) % 8 == 0:
                        print("Screened row groups", len(results), "of", len(work))
        finally:
            gc.unfreeze()
            STATE = None
        folder = tmp / "inputs"
        folder.mkdir()
        summary = assemble(tmp, results, groups, fallback, folder, receipt["approved"])
        summary.update(source=receipt, parser=PARSER, target=TARGET, evaluation=coverage)
        print(summary["limits"])
        (folder / "manifest.json").write_text(json.dumps(summary, indent=2))
        folder.rename(base / "inputs")


if __name__ == "__main__":
    main()
