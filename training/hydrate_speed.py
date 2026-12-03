"""Run NVIDIA's pinned SPEED reconstruction row by row and preserve completed work."""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import signal
import sqlite3
import tempfile
from urllib.parse import urlsplit
import zlib

if __package__:
    from . import corpus_sources, corpus_speed
else:
    import corpus_sources
    import corpus_speed

VENDOR_REVISION = "3a9b9eb981ab7a3ea0ebd517cbd4fca1d586768b"
VENDOR_HASH = "640de89c585d6e7a7ad8a5e09ef3621c3471e459e992848d1387f43d7e47ec8a"
VENDOR_URL = f"https://raw.githubusercontent.com/NVIDIA-NeMo/Gym/{VENDOR_REVISION}/benchmarks/speed-bench/prepare.py"
CNN_REVISION = "96df5e686bee6baa90b8bee7c28b81fa3fa6223d"


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(encoded(value) + b"\n")
    tmp.replace(path)


def vendor_module(cache):
    name = "nvidia_speed_prepare.py"
    corpus_sources.acquire(cache, [dict(path=name, sha256=VENDOR_HASH, url=VENDOR_URL)], download=True)
    spec = importlib.util.spec_from_file_location("nvidia_speed_prepare", cache / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # The official row names the CNN snapshot. The official loader omits this
    # argument, so make its existing load_dataset call use that same snapshot.
    module.DATASETS_AND_LOADERS_FUNCTIONS["abisee/cnn_dailymail"] = (
        lambda repo, config: module.load_dataset(repo, config, split="test", revision=CNN_REVISION))
    return module


def bind(db, identity):
    db.executescript("""
        PRAGMA journal_mode=DELETE;
        PRAGMA synchronous=FULL;
        CREATE TABLE IF NOT EXISTS identity(k INTEGER PRIMARY KEY CHECK(k=1), value BLOB NOT NULL);
        CREATE TABLE IF NOT EXISTS rows(config TEXT, ordinal INTEGER, question TEXT, payload BLOB,
                                        PRIMARY KEY(config,ordinal), UNIQUE(config,question)) WITHOUT ROWID;
    """)
    value = encoded(identity)
    previous = db.execute("SELECT value FROM identity WHERE k=1").fetchone()
    if previous and previous[0] != value:
        raise ValueError("The state was created for a different SPEED revision, resolver or runtime.")
    db.execute("INSERT OR IGNORE INTO identity VALUES(1,?)", (value,))
    db.commit()


def fetch_raw(config):
    from huggingface_hub import hf_hub_download
    raw = Path(hf_hub_download(repo_id="nvidia/SPEED-Bench", repo_type="dataset",
                              filename=f"{config}/test-00000-of-00001.parquet", revision=corpus_speed.REVISION))
    if corpus_sources.sha_file(raw) != corpus_speed.CONFIGS[config][1]:
        raise ValueError(f"Original SPEED checksum failed for {config}")
    return raw


def access_failure(err):
    # datasets wraps HF gated errors as DatasetNotFoundError, preserving the cause.
    chain = []
    while err is not None and id(err) not in {id(item) for item in chain}:
        chain.append(err)
        err = err.__cause__ or err.__context__
    names = {type(item).__name__ for item in chain}
    statuses = {getattr(getattr(item, "response", None), "status_code", None) for item in chain}
    if "GatedRepoError" in names or statuses & {401, 403}:
        return "access-denied"
    if names & {"DatasetNotFoundError", "RepositoryNotFoundError", "FileNotFoundError", "ConnectError",
                "MaxRetryError", "ConnectionError", "ReadTimeout", "TimeoutError", "FSTimeoutError"}:
        return "source-unavailable"
    return None


class TurnDigest:
    def __init__(self):
        self.value = hashlib.sha256()

    def add(self, text, witness):
        self.value.update(encoded([witness, hashlib.sha256(text.encode()).hexdigest()]) + b"\n")


def stage_config(db, raw, config, vendor, resolver, inaccessible, stopping):
    errors = Counter()
    for i, row in enumerate(corpus_sources.rows_from(raw)):
        if stopping():
            break
        done = db.execute("SELECT question FROM rows WHERE config=? AND ordinal=?", (config, i)).fetchone()
        if done:
            if done[0] != row["question_id"]:
                raise ValueError(f"Stored SPEED identity differs for {config}/{i}")
            continue
        src = row["source"]
        masked = any(corpus_speed.MASK in v for v in row["turns"])
        if masked and src in inaccessible:
            errors[(src, inaccessible[src])] += 1
            continue
        try:
            resolved = resolver._fetch_all_turns_data(row.copy(), config)
            item = vendor._convert_row(resolved, config, output_format="raw")
            corpus_speed.add_config(TurnDigest(), config, [row], [item])
        except Exception as error:
            reason = access_failure(error)
            if reason:
                inaccessible[src] = reason
            else:
                reason = type(error).__name__
            errors[(src, reason)] += 1
            if errors[(src, reason)] == 1:
                # Log IDs, class names and public source URLs. Exception messages
                # can include presigned links or benchmark text.
                print("UNRESOLVED", config, row["question_id"], reason, src, flush=True)
            continue
        db.execute("INSERT INTO rows VALUES(?,?,?,?)",
                   (config, i, row["question_id"], zlib.compress(encoded(item), 1)))
        if i % 32 == 0:
            db.commit()
    db.commit()
    return [{"source": src, "reason": why, "rows": n} for (src, why), n in sorted(errors.items())]


def verify_export(db, raw, config, output):
    final = output / (config + ".jsonl")
    sink = TurnDigest()
    with tempfile.NamedTemporaryFile(dir=output, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with tmp.open("wb") as out:
            for (payload,) in db.execute("SELECT payload FROM rows WHERE config=? ORDER BY ordinal", (config,)):
                out.write(zlib.decompress(payload) + b"\n")
        with tmp.open(encoding="utf-8") as stream:
            counts = corpus_speed.add_config(sink, config, corpus_sources.rows_from(raw), map(json.loads, stream))
        if counts["rows"] != corpus_speed.CONFIGS[config][0]:
            raise ValueError(f"Incomplete export for {config}")
        sha = corpus_sources.sha_file(tmp)
        if final.exists():
            if corpus_sources.sha_file(final) != sha:
                raise ValueError(f"Existing verified export differs for {config}")
        else:
            tmp.replace(final)
        return {**counts, "sha256": sha, "turn_digests_sha256": sink.value.hexdigest()}
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "state", "vendor-cache"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    for path in (args.output, args.state.parent, args.vendor_cache):
        path.mkdir(exist_ok=True, parents=True)
    runtime = {name: importlib.metadata.version(name) for name in ("datasets", "numpy", "pandas", "pyarrow",
                                                                   "tiktoken", "huggingface-hub")}
    identity = dict(format_version=1, dataset_revision=corpus_speed.REVISION, vendor_commit=VENDOR_REVISION,
                    vendor_sha256=VENDOR_HASH, cnn_revision=CNN_REVISION, packages=runtime)
    stop = []
    for sig in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, lambda signum, frame: stop.append(signum))
    with Path(str(args.state) + ".lock").open("a") as lock, sqlite3.connect(args.state) as db:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bind(db, identity)
        vendor = vendor_module(args.vendor_cache)
        inaccessible = {}
        report = dict(identity=identity, status="in-progress", configs={})
        for config, (expected, raw_hash) in corpus_speed.CONFIGS.items():
            raw = fetch_raw(config)
            errors = stage_config(db, raw, config, vendor, vendor._ExternalDataResolver(), inaccessible, lambda: bool(stop))
            ready = db.execute("SELECT COUNT(*) FROM rows WHERE config=?", (config,)).fetchone()[0]
            result = dict(expected=expected, completed=ready, unresolved=expected-ready, errors=errors,
                          pinned_parquet_sha256=raw_hash)
            if ready == expected:
                result["verified"] = verify_export(db, raw, config, args.output)
            report["configs"][config] = result
            atomic_json(args.output / "hydration-status.json", report)
            print("SPEED_CONFIG", config, ready, expected, flush=True)
            if stop:
                return 75
        total = sum(s["completed"] for s in report["configs"].values())
        complete = total == 7024 and all("verified" in u for u in report["configs"].values())
        report.update(status="verified" if complete else "partial", completed=total, expected=7024)
        atomic_json(args.output / "hydration-status.json", report)
        return 0 if complete else 3


if __name__ == "__main__":
    raise SystemExit(main())
