"""Create canonical supervised Qwen3-8B examples from one public generation policy."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import multiprocessing as mp
from pathlib import Path
import tempfile

from ..acquire_released import verify_file
from ..corpus_sources import sha_file
from ..native_export_contract import TARGET
from .shared_reference import check_conversation, read
from .shared_rows import FORMAT, MAX_LENGTH, TEXT, verify
from .shared_selection import inputs, token_key

POLICY = "public-sampled-qwen3-8b"
STATE = None


def schema():
    import pyarrow as pa
    return pa.schema([(k, pa.string()) for k in TEXT] + [
        ("turn_index", pa.int32()), ("origin_row", pa.int32()),
        ("prompt_ids", pa.list_(pa.int32())), ("completion_ids", pa.list_(pa.int32())),
        ("prompt_key", pa.binary(32))])


def encode(row, record, name, tok, screen, totals, blocked):
    uid, group, source, expected, _, position = record
    n = check_conversation(row, expected)
    totals["examined"] += n
    messages = row["conversations"]
    # A single overlap disqualifies every member of the family, including preceding shards.
    if any(screen.hit(m["content"]) for m in messages):
        blocked.add(group)
        totals["direct_overlap"] += n
        return []
    if any(not m["content"].strip() or any(s in m["content"] for s in
           ("<think>", "</think>", "<|im_start|>", "<|im_end|>", "<|endoftext|>")) for m in messages):
        totals["invalid_chat"] += n
        return []
    examples = []
    for i, size in enumerate(row["assistant_token_stats"]["assistant_turn_tokens"]):
        if size > MAX_LENGTH:
            totals["over_length"] += 1
            continue
        j = 2 * i + 1
        answer = messages[j]["content"]
        tokens = tok.encode(answer, add_special_tokens=False)
        if (len(tokens) != size or set(tok.all_special_ids).intersection(tokens)
                or tok.decode(tokens, clean_up_tokenization_spaces=False) != answer):
            totals["invalid_reply_or_history"] += n - i
            break
        if len(tokens) < 2:
            totals["short_reply"] += 1
            continue
        ctx = list(tok.apply_chat_template(messages[:j], tokenize=True, return_dict=False,
                                           enable_thinking=False, add_generation_prompt=True))
        if not ctx or len(ctx) + len(tokens) > MAX_LENGTH:
            totals["over_length"] += 1
            continue
        examples.append(dict(id=f"{uid}/assistant/{i+1}", conversation_id=uid, group_id=group,
                             source=source, turn_index=i+1, origin=POLICY, origin_row=position,
                             origin_shard=name, prompt_ids=ctx, completion_ids=tokens, prompt_key=token_key(ctx)))
    totals["encoded"] += len(examples)
    return examples


def process(item):
    import pyarrow as pa
    import pyarrow.parquet as pq
    idx, name, info = item
    root, tmp, lookup, tok, screen = STATE
    pa.set_cpu_count(1)
    path = root / name
    verify_file(path, info)
    counts, blocked = Counter(), set()
    output = tmp / f"part-{idx:02d}.parquet"
    pos = 0
    with pq.ParquetFile(path) as shard, pq.ParquetWriter(output, schema(), compression="zstd") as writer:
        for b in shard.iter_batches(batch_size=512, use_threads=False):
            result = []
            for row in b.to_pylist():
                record = lookup.get(row["id"])
                if record is not None:
                    if record[-2:] != (idx, pos):
                        raise ValueError("A training record moved between shards")
                    result.extend(encode(row, record, name, tok, screen, counts, blocked))
                pos += 1
            if result:
                writer.write_table(pa.Table.from_pylist(result, schema=schema()))
            if pos % 32768 == 0:
                print("Progress", name, pos, dict(counts))
    print("Screened", name, dict(counts))
    return output, counts, blocked


def consolidate(parts, folder, held, expected):
    """Resolve family exclusions and repeated prompts globally in fixed shard order."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    totals, blocked = Counter(), set()
    for _, counts, flagged in parts:
        totals.update(counts)
        blocked.update(flagged)
    reasons = ["direct_overlap", "invalid_chat", "over_length", "invalid_reply_or_history", "short_reply"]
    if totals["examined"] != expected or sum(totals[k] for k in reasons) + totals["encoded"] != expected:
        raise ValueError("Reply counts do not reconcile before deduplication")
    seen = set()
    groups, conversations, prompts = held
    sources = Counter()
    files = {}
    for path, _, _ in sorted(parts):
        out = folder / path.name
        count = 0
        with pq.ParquetFile(path) as f, pq.ParquetWriter(
                out, schema().remove(len(schema()) - 1), compression="zstd") as writer:
            for batch in f.iter_batches(batch_size=2048, use_threads=False):
                keep = []
                for group, uid, key, source in zip(*[batch.column(k).to_pylist() for k in
                                                     ("group_id", "conversation_id", "prompt_key", "source")]):
                    if group in groups or uid in conversations:
                        raise ValueError("Held-out family entered the training pool")
                    if group in blocked:
                        totals["family_overlap"] += 1
                    elif key in prompts:
                        totals["validation_prompt"] += 1
                    elif key in seen:
                        totals["duplicate_prompt"] += 1
                    else:
                        seen.add(key)
                        sources[source] += 1
                        keep.append(True)
                        continue
                    keep.append(False)
                passed = batch.filter(pa.array(keep))
                if passed.num_rows:
                    table = pa.Table.from_batches([passed]).drop(["prompt_key"])
                    writer.write_table(table)
                    count += passed.num_rows
        if count:
            files[out.name] = dict(sha256=sha_file(out), replies=count)
        else:
            out.unlink()
    totals["train_replies"] = len(seen)
    if not seen or totals["encoded"] != len(seen) + sum(
            totals[k] for k in ("family_overlap", "validation_prompt", "duplicate_prompt")):
        raise ValueError("Final training reply counts disagree")
    return files, dict(sources), dict(totals), len(blocked)


def prepare(root, base, workers):
    global STATE
    from transformers import AutoTokenizer
    from .shared_lineage import verify_local
    from .shared_screen import build_screen

    if (base / "train").exists() or workers < 1:
        raise ValueError("Choose a fresh training destination and at least one worker")
    reference = base / "reference"
    inv, core, corpus, held, lookup, selection = inputs(root, base)
    snap = read(root / "teacher-snapshot.json")
    path = Path(snap["path"])
    if (snap["revision"] != TARGET or path.name != TARGET
            or any(sha_file(path / f) != h for f, h in core["tokenizer_files"].items())):
        raise ValueError("Frozen tokenizer changed")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    screen, coverage = build_screen(root, corpus, tok)
    print("Checked evaluation sources", coverage)
    audit = verify_local(root)
    print("Verified local assignments", audit)
    with tempfile.TemporaryDirectory(dir=base, prefix="build-") as temp:
        tmp = Path(temp)
        folder = tmp / "train"
        folder.mkdir()
        STATE = reference, tmp, lookup, tok, screen
        work = [(i, name, info) for i, (name, info) in enumerate(sorted(inv["public"]["files"].items()))]
        gc.collect()
        gc.freeze()
        try:
            with mp.get_context("fork").Pool(min(workers, len(work))) as pool:
                results = pool.map(process, work, chunksize=1)
        finally:
            gc.unfreeze()
            STATE = None
        print("Consolidating shards")
        files, sources, totals, blocked = consolidate(results, folder, held, selection["before_reply_checks"])
        manifest = dict(format=FORMAT, max_length=MAX_LENGTH, tokenizer_revision=TARGET,
                        tokenizer_files=core["tokenizer_files"], train_replies=totals["train_replies"],
                        files=files, origin=POLICY, generation=inv["public"], thinking=inv["thinking"],
                        temperature=inv["temperature"], top_p=inv["top_p"], target_revision=None,
                        source_manifest_sha256=sha_file(reference / "manifest.json"),
                        grouped_manifest_sha256=core["corpus_manifest_sha256"], sources=sources,
                        selection=dict(selection), counts=totals, blocked_groups=blocked,
                        evaluation=coverage, local_audit=audit, reserved_groups=len(held[0]),
                        reserved_conversations=len(held[1]), reserved_prompt_keys=len(held[2]))
        print("Counts before independent read", totals)
        manifest["verification"] = verify(folder, manifest)
        if sum(sources.values()) != manifest["verification"]["train_replies"]:
            raise ValueError("Training total disagrees with source counts")
        (folder / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
        folder.rename(base / "train")
        print("Verified and published shared dataset", manifest["verification"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    prepare(args.root, args.base, args.workers)
