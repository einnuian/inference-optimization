"""Regenerate original assistant slots with a frozen Qwen teacher and resumable per-shard state."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sqlite3
import tempfile
import zlib

if __package__:
    from .corpus_sources import sha_file
else:
    from corpus_sources import sha_file

POLICY = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, repetition_penalty=1.0,
              presence_penalty=0.0, frequency_penalty=0.0, enable_thinking=False,
              sequence_limit=8192, completion_limit=4096, base_seed=42,
              history_encoding="Decode each regenerated completion with skip_special_tokens=True and clean_up_tokenization_spaces=False. Re-render the official chat template with add_generation_prompt=True and enable_thinking=False.")
ROLES = {"system": "system", "human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant"}


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def seed_for(conversation_id, turn_index):
    data = dump([42, conversation_id, turn_index]).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:4], "big") & 0x7fffffff


def bind(db, identity):
    db.executescript("""
        PRAGMA journal_mode=DELETE;
        PRAGMA synchronous=FULL;
        CREATE TABLE IF NOT EXISTS identity (key INTEGER PRIMARY KEY CHECK(key=1), value TEXT);
        CREATE TABLE IF NOT EXISTS finished (idx INTEGER PRIMARY KEY, conversation TEXT UNIQUE NOT NULL);
        CREATE TABLE IF NOT EXISTS turns (idx INTEGER, pos INTEGER, outcome TEXT, data BLOB,
                                         PRIMARY KEY(idx,pos)) WITHOUT ROWID;
    """)
    saved = db.execute("SELECT value FROM identity WHERE key=1").fetchone()
    value = dump(identity)
    if saved and saved[0] != value:
        raise ValueError("Cannot resume: the source, teacher, tokenizer, policy, runtime or shard selection changed.")
    db.execute("INSERT OR IGNORE INTO identity VALUES(1,?)", (value,))
    db.commit()


def save(db, idx, pos, outcome, value):
    db.execute("INSERT INTO turns VALUES(?,?,?,?)", (idx, pos, outcome, zlib.compress(dump(value).encode(), 1)))


def next_request(db, idx, row, engine):
    cid = row["conversation_id"]
    history = []
    any_assistant = False
    for pos, turn in enumerate(row["original_conversations"]):
        role = ROLES[turn["from"]]
        if role != "assistant":
            history.append(dict(role=role, content=turn["value"]))
            continue
        any_assistant = True
        if not history or history[-1]["role"] != "user":
            raise ValueError(f"Assistant turn lacks a user prefix: {cid}/{pos}")
        existing = db.execute("SELECT outcome,data FROM turns WHERE idx=? AND pos=?", (idx, pos)).fetchone()
        if existing:
            if existing[0] != "generated":
                break
            previous = json.loads(zlib.decompress(existing[1]))
            history.append(dict(role="assistant", content=engine.decode(previous["completion_ids"])))
            continue
        ids = engine.encode(history)
        if not ids:
            raise ValueError(f"Tokenizer produced an empty prefix: {cid}/{pos}")
        cap = min(POLICY["completion_limit"], POLICY["sequence_limit"] - len(ids))
        if cap <= 0:
            for later, target in enumerate(row["original_conversations"][pos:], pos):
                if ROLES[target["from"]] == "assistant":
                    reason = "overlong-prompt" if later == pos else "earlier-turn-exceeded-context"
                    save(db, idx, later, "skipped", dict(conversation_id=cid, turn_index=later,
                                                         reason=reason, blocking_prompt_tokens=len(ids)))
            break
        return dict(idx=idx, pos=pos, row=row, ids=ids, cap=cap, seed=seed_for(cid, pos))
    if not any_assistant:
        save(db, idx, -1, "skipped", dict(conversation_id=cid, reason="no-original-assistant-slot"))
    db.execute("INSERT INTO finished VALUES(?,?)", (idx, cid))
    return None


def generate_batch(db, batch, engine, revision, stopping):
    pending = batch
    while pending:
        if stopping():
            return False
        requests = []
        with db:
            for idx, row in pending:
                req = next_request(db, idx, row, engine)
                if req is not None:
                    requests.append(req)
        if not requests:
            break
        outputs = engine.generate(requests)
        if len(outputs) != len(requests):
            raise ValueError("Teacher returned an unexpected batch size.")
        with db:
            for req, output in zip(requests, outputs):
                ids, completion, reason, stop_reason = output
                if ids != req["ids"] or not completion or len(completion) > req["cap"] or reason not in {"stop", "length"}:
                    raise ValueError("Teacher returned mismatched prompt IDs, length or finish reason.")
                row, pos = req["row"], req["pos"]
                result = {k: row[k] for k in ("conversation_id", "group_id", "source", "split")}
                result.update(id=f"{row['conversation_id']}/assistant/{pos}", turn_index=pos,
                              conversation_index=req["idx"], seed=req["seed"],
                              prompt_ids=ids, completion_ids=completion,
                              assistant_loss_mask=[0] * len(ids) + [1] * len(completion),
                              target_revision=revision, tokenizer_revision=revision,
                              finish_reason=reason, stop_reason=stop_reason,
                              generation_config={**POLICY, "max_tokens": req["cap"], "stop_token_ids": engine.stop_ids})
                save(db, req["idx"], pos, "generated", result)
        pending = [(r["idx"], r["row"]) for r in requests]
    return not stopping()


def run_rows(db, path, engine, identity, stopping):
    with path.open(encoding="utf-8") as stream:
        return run_stream(db, stream, engine, identity, stopping)


def run_stream(db, stream, engine, identity, stopping):
    batch = []
    for idx, line in enumerate(stream):
        if stopping():
            return False
        if identity["stop_index"] is not None and idx >= identity["stop_index"]:
            break
        if idx < identity["start_index"] or idx % identity["num_shards"] != identity["shard_index"]:
            continue
        row = json.loads(line)
        if row["split"] != identity["split"] or row["conversation_id"] != row["id"]:
            raise ValueError(f"Invalid conversation identity or unexpected split at input row {idx}")
        done = db.execute("SELECT conversation FROM finished WHERE idx=?", (idx,)).fetchone()
        if done:
            if done[0] != row["conversation_id"]:
                raise ValueError(f"Resume conversation mismatch at row {idx}")
            continue
        batch.append((idx, row))
        if len(batch) == identity["batch_size"]:
            if not generate_batch(db, batch, engine, identity["revision"], stopping):
                return False
            batch.clear()
    return generate_batch(db, batch, engine, identity["revision"], stopping)


class VllmTeacher:
    def __init__(self, model_path, batch_size):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
        self.params = SamplingParams
        self.llm = LLM(model=model_path, tokenizer=model_path, dtype="bfloat16", tensor_parallel_size=1,
                       max_model_len=POLICY["sequence_limit"], max_num_seqs=batch_size, seed=42,
                       trust_remote_code=False, generation_config="vllm")

    def encode(self, history):
        return list(self.tokenizer.apply_chat_template(history, add_generation_prompt=True, tokenize=True,
                                                      return_dict=False, enable_thinking=False))

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def generate(self, requests):
        prompts = [dict(prompt_token_ids=r["ids"]) for r in requests]
        sampler = {k: POLICY[k] for k in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty",
                                          "presence_penalty", "frequency_penalty")}
        # Qwen lists additional end-of-turn IDs in the pinned generation config.
        params = [self.params(**sampler, seed=r["seed"], max_tokens=r["cap"], stop_token_ids=self.stop_ids)
                  for r in requests]
        out = self.llm.generate(prompts, sampling_params=params, use_tqdm=False)
        return [(list(x.prompt_token_ids), list(x.outputs[0].token_ids), x.outputs[0].finish_reason,
                 x.outputs[0].stop_reason) for x in out]


def publish(db, output, identity):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "export"
        staged.mkdir()
        counts = {}
        for status, filename in (("generated", "turns.jsonl"), ("skipped", "skips.jsonl")):
            counts[status] = 0
            with (staged / filename).open("wb") as stream:
                for (payload,) in db.execute("SELECT data FROM turns WHERE outcome=? ORDER BY idx,pos", (status,)):
                    stream.write(zlib.decompress(payload) + b"\n")
                    counts[status] += 1
        manifest = dict(identity=identity, counts=counts,
                        conversations=db.execute("SELECT count(*) FROM finished").fetchone()[0],
                        files={name: sha_file(staged / name) for name in ("turns.jsonl", "skips.jsonl")})
        if manifest["conversations"] == 0:
            raise ValueError("The selected source range and shard contain zero conversations.")
        (staged / "manifest.json").write_text(dump(manifest) + "\n")
        if output.exists():
            if (output / "manifest.json").read_bytes() != (staged / "manifest.json").read_bytes() or any(
                    sha_file(output / name) != sha for name, sha in manifest["files"].items()):
                raise ValueError(f"Immutable output differs from the resumed export: {output}")
        else:
            staged.rename(output)
    return manifest


def verify_corpus(input_path, manifest, stage, split):
    policy = json.loads(manifest.read_text())
    status = policy.get("coverage_status")
    final = stage == "final"
    if (split == "test" or input_path.name == "train-full.jsonl") and not final:
        raise ValueError("The full training file and final test split require the final generation stage.")
    if final:
        wanted = {"qualitative.jsonl", "throughput_1k.jsonl", "throughput_2k.jsonl",
                  "throughput_8k.jsonl", "throughput_16k.jsonl"}
        speed_files = [s for s in policy["evaluation_coverage"] if s.get("kind") == "speed"]
        covered = {s["name"] for s in speed_files if s.get("revision") == "fa4e669bee2a4393c56aa8ed05a7c667897f9590"
                   and s.get("source_ids_sha256") and s.get("sha256")}
        if status != "registered-native-protocol" or covered != wanted or sum(s["rows"] for s in speed_files) != 7024:
            raise ValueError("Final generation requires the registered five-config SPEED-Bench coverage manifest.")
    expected = policy["files"].get(input_path.name)
    if not expected or sha_file(input_path) != expected:
        raise ValueError(f"Corpus input checksum differs from the registered manifest: {input_path}")
    return dict(source_sha256=expected, coverage_status=status, corpus_manifest_sha256=sha_file(manifest))


def main():
    import importlib.metadata as versions
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "snapshot", "state", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="Default: manifest.json next to the registered source file.")
    parser.add_argument("--stage", choices=("pilot", "development", "final"), default="pilot")
    parser.add_argument("--split", required=True, choices=("train", "validation_selection", "validation_calibration", "test"))
    parser.add_argument("--final-test", action="store_true", help="Generate test completions only for final evaluation.")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--stop-index", type=int)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if (args.split == "test") != args.final_test:
        parser.error("The test split requires --final-test; other splits cannot use that flag.")
    if not (0 <= args.shard_index < args.num_shards and args.start_index >= 0 and args.batch_size > 0 and
            (args.stop_index is None or args.stop_index > args.start_index)):
        parser.error("Invalid shard, batch size or index range.")
    stop = []
    for sig in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, lambda signum, frame: stop.append(signum))
    corpus_identity = verify_corpus(args.input, args.manifest or (args.input.parent / "manifest.json"), args.stage, args.split)
    snap = json.loads(args.snapshot.read_text())
    rev, path = snap["revision"], Path(snap["path"])
    if snap["model_id"] != "Qwen/Qwen3-8B" or not re.fullmatch("[a-f0-9]{40}", rev) or path.name != rev:
        raise ValueError("Expected the frozen Qwen/Qwen3-8B snapshot at its revision-named Hub path.")
    model_config = json.loads((path / "generation_config.json").read_text())
    stops = model_config["eos_token_id"]
    stops = [stops] if isinstance(stops, int) else list(stops)
    runtime = {name: versions.version(name) for name in ("vllm", "transformers", "torch")}
    if runtime["vllm"].split("+")[0] != "0.25.1":
        raise ValueError(f"Expected pinned vLLM 0.25.1, found {runtime['vllm']}.")
    identity = {k: getattr(args, k) for k in ("split", "start_index", "stop_index", "shard_index", "num_shards", "batch_size")}
    identity.update(format_version=1, revision=rev, model_id=snap["model_id"], stage=args.stage, **corpus_identity,
                    policy=POLICY, stop_token_ids=stops, runtime=runtime, script_sha256=sha_file(Path(__file__)),
                    tokenizer_files={p.name: sha_file(p) for p in path.iterdir() if p.name in {
                        "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"}})
    args.state.parent.mkdir(parents=True, exist_ok=True)
    with Path(str(args.state) + ".lock").open("a") as lock, sqlite3.connect(args.state) as db:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bind(db, identity)
        teacher = VllmTeacher(str(path), args.batch_size)
        teacher.stop_ids = stops
        if not run_rows(db, args.input, teacher, identity, lambda: bool(stop)):
            return 75
        print(dump(publish(db, args.output, identity)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
