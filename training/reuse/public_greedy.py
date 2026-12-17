"""Screen independent, public Qwen answers without changing the frozen study.

Only first-turn prompts from the project's approved 100k training subset can
enter the pool. Exclude the complete 10k subset and every group already seen
in either frozen split. A separate audit counts publicly available validation
prompts without admitting their answers. Never label a public response with
the local teacher revision. Only the tokenizer is pinned to that revision.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import tempfile

from .. import corpus_overlap, prepare_corpus
from ..acquire_released import verify_file
from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from .artifacts import digest, read
from .train import DATA_SHA

PINS = Path(__file__).with_name("public_greedy.json")


def checked(folder, manifest, name):
    path = folder/name
    if sha_file(path) != manifest["files"][name]:
        raise ValueError("Changed input: "+name)
    with path.open() as f:
        for s in f:
            yield json.loads(s)


def key(messages):
    return digest([(m["role"], m["content"]) for m in messages])


def first_turn(row):
    if row.get("status") != "success":
        return None
    turns = row["conversations"]
    j = 0
    while j < len(turns) and turns[j]["role"] == "system":
        j += 1
    if j+1 >= len(turns) or turns[j]["role"] != "user" or turns[j+1]["role"] != "assistant":
        return None
    return key(turns[:j+1]), turns[j+1]["content"]


def inventory(root):
    local = root/"data/local-round1"
    orig = root/"data/grouped-final"
    if sha_file(local/"manifest.json") != DATA_SHA:
        raise ValueError("Frozen corpus changed")
    m = read(local/"manifest.json")
    core = m["core"]
    if sha_file(orig/"manifest.json") != core["corpus_manifest_sha256"]:
        raise ValueError("Source subset changed")
    corpus = read(orig/"manifest.json")
    if corpus["coverage_status"] != "registered-native-protocol":
        raise ValueError("Incomplete evaluation coverage")
    groups = {r["group_id"]: r["split"] for r in checked(local, m, "group-assignments.jsonl")}
    current = {g for g, split in groups.items() if split == "validation_selection"}
    protected = set(groups)
    protected.update(r["group_id"] for r in checked(orig, corpus, "train-10k.jsonl"))
    validation = {}
    candidates = {}
    ambiguous = set()
    for file in ["validation-selection.jsonl", "train-100k.jsonl"]:
        for r in checked(orig, corpus, file):
            h = key(r["messages"])
            g = r["group_id"]
            if g in current:
                validation.setdefault(h, set()).add(g)
            if file == "train-100k.jsonl" and r["split"] == "train" and g not in protected:
                if h in candidates:
                    ambiguous.add(h)
                else:
                    candidates[h] = (r["conversation_id"], g, r["source"], r["messages"])
    for h in ambiguous | validation.keys():
        candidates.pop(h, None)
    if not current or set().union(*validation.values()) != current:
        raise ValueError("Validation group coverage differs")
    if any(v[1] in protected for v in candidates.values()):
        raise ValueError("Overlapping groups")
    print("Allowed prompts", len(candidates), "protected groups", len(protected),
          "validation groups", len(current), flush=True)
    return core, corpus, candidates, validation


def records(pins):
    """Use one temporary public Parquet shard at a time on the worker."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    for filename, info in sorted(pins["files"].items()):
        with tempfile.TemporaryDirectory(prefix="hpml-opb-") as temp:
            path = Path(hf_hub_download(pins["id"], filename, revision=pins["revision"],
                                        repo_type="dataset", token=False, cache_dir=temp))
            verify_file(path, info)
            with pq.ParquetFile(path) as source:
                print("Verified", filename, source.metadata.num_rows, flush=True)
                for batch in source.iter_batches(batch_size=512):
                    yield from batch.to_pylist()


def match(rows, candidates, validation):
    public, hits = {}, set()
    counts = Counter()
    blocked = set()
    for row in rows:
        counts["public_rows"] += 1
        p = first_turn(row)
        if p is None:
            counts["bad_role_or_status"] += 1
            continue
        h, answer = p
        if h in validation:
            counts["validation_matches"] += 1
            hits.update(validation[h])
            continue
        if h not in candidates:
            continue
        _, group, source, _ = candidates[h]
        if source != row["source"]:
            counts["wrong_source"] += 1
            continue
        if h in public:
            counts["ambiguous_public"] += 1
            blocked.add(group)
        elif (not isinstance(answer, str) or not answer.strip()
              or any(mark in answer for mark in ("<think>", "</think>", "<|im_start|>", "<|im_end|>"))):
            counts["empty_or_template_markup"] += 1
            blocked.add(group)
        else:
            public[h] = (digest(row["id"]), answer)
    counts["validation_groups_found"] = len(hits)
    counts["unique_training_prompts"] = len(public)
    return public, counts, blocked


def tokenize(candidates, public, index, tokenizer, blocked, totals):
    """Drop the whole group after a benchmark hit. Keep one row per remaining group."""
    pool = {}
    for h in sorted(public):
        uid, g, source, messages = candidates[h]
        rid, answer = public[h]
        text = corpus_overlap.normalized(answer)
        if text and index.match(text):
            totals["answer_overlap"] += 1
            blocked.add(g)
            continue
        if g in blocked or g in pool:
            continue
        ctx = list(tokenizer.apply_chat_template(messages, return_dict=False, tokenize=True,
                                                add_generation_prompt=True, enable_thinking=False))
        ids = tokenizer.encode(answer, add_special_tokens=False)
        if not 2 <= len(ids) <= 4096 or not ctx or len(ctx)+len(ids) > 8192:
            totals["length_rejected"] += 1
            continue
        if (set(ids) & set(tokenizer.all_special_ids)
                or tokenizer.decode(ids, clean_up_tokenization_spaces=False) != answer):
            totals["non_roundtripping"] += 1
            continue
        pool[g] = dict(id=digest([uid, rid]), group_id=g, source=source, prompt_ids=ctx,
                       completion_ids=ids)
    return [pool[g] for g in sorted(pool.keys()-blocked)]


def main():
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    core, corpus, candidates, validation = inventory(args.root)
    snap = read(args.root/"teacher-snapshot.json")
    path = Path(snap["path"])
    if (snap["revision"] != TARGET or path.name != TARGET
            or any(sha_file(path/f) != h for f, h in core["tokenizer_files"].items())):
        raise ValueError("Tokenizer changed")
    index, coverage = prepare_corpus.index_evaluations(
        args.root/"benchmarks", args.root/"data/raw", args.root/"data/speed-v11-native")
    if coverage != corpus["evaluation_coverage"]:
        raise ValueError("Benchmark inventory changed")
    print("Verified benchmark coverage", len(coverage), flush=True)
    pins = read(PINS)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    public, totals, blocked = match(records(pins), candidates, validation)
    if totals["public_rows"] != 1420909 or not public:
        raise ValueError("Unexpected public input")
    print("Matched", totals, flush=True)
    pool = tokenize(candidates, public, index, tokenizer, blocked, totals)
    if not pool:
        raise ValueError("No eligible additional groups")
    data = args.out/"candidates.jsonl"
    with data.open("x") as f:
        for row in pool:
            f.write(json.dumps(row, separators=(",", ":"))+"\n")
    summary = dict(release=os.environ["REUSE_COMMIT"], pool_sha256=sha_file(data), data=DATA_SHA,
                   inventory=core["frozen_benchmark_inventory_sha256"], counts=totals,
                   source=pins["id"], revision=pins["revision"], tokenizer_revision=TARGET,
                   template="Qwen3-8B non-thinking", annotated_target="Qwen3-8B, greedy, SGLang",
                   training_prompts_checked=len(candidates), blocked_groups=len(blocked),
                   validation_groups=len(set().union(*validation.values())), retained=len(pool),
                   prompt_tokens=sum(len(r["prompt_ids"]) for r in pool),
                   completion_tokens=sum(len(r["completion_ids"]) for r in pool),
                   sources=Counter(r["source"] for r in pool))
    write_json(args.out/"receipt.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
