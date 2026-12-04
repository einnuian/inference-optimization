"""Acquire and validate immutable input revisions for grouped training preparation."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

REVISION = "af60f3c18201652a83a93f46fcfee1b646ba3df7"
EXPECTED_ROWS = 1_420_909
SHARDS = (
    "06d223e493c9e3822c7862ae0705c1a0e4705fd21385276917fc8348e7ce7b0f",
    "b596ee25d864caee19f34f9dd26dbddbff08b8b8b7621b12307aca4999eb92ab",
    "4f19b5301415821c3668f51c2c9efd4d8273f3bc996a17ebb4ab9a774b366ded",
    "bcb8dba3d5404f2a1e3efda56d32455ccb8341ac1c62c71b46910570b2a304cc",
    "0bf70a9f4d429bedc055d14055eef7d3c1d015e10f819036089daf9503422d55",
    "932bde36acc6887b7c176bad9ffa5b83d1850b2e8735e302613b85976ac9a12d",
)
UPSTREAM = (
    ("metamath", "meta-math/MetaMathQA", "aa4f34d3d2d3231299b5b03d9b3e5a20da45aa18",
     "MetaMathQA-395K.json", "fb39a5d8c05c042ece92eae37dfd5ea414a5979df2bf3ad3b86411bef8205725"),
    ("ultrainteract", "openbmb/UltraInteract_sft", "2b102e45f52d1f28b69db810e0d2f48db456272e",
     "0000_sft.parquet", "b7496fbd08ad26af0ebe06346d0fc5b59b5fd0182058f64e3329d5786afe87bc"),
)
BENCHMARK_FILE = {"gsm8k": "gsm.jsonl", "math500": "math.jsonl", "aime25": "aime.parquet",
                  "humaneval": "human.gz", "mbpp": "mbpp.json", "livecodebench": "lcb.jsonl"}


def sha_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_inventory(benchmark_dir):
    specs = []
    for i, sha in enumerate(SHARDS):
        name = f"data/train-{i:05d}-of-00006.parquet"
        specs.append(("open-perfectblend", "mlabonne/open-perfectblend", REVISION, name, sha))
    for directory, repo, revision, name, sha in [*specs, *UPSTREAM]:
        yield dict(path=f"{directory}/{name}", revision=revision, sha256=sha, hf_repo=repo, hf_path=name,
                   url=f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}")
    if benchmark_dir is None:
        return
    for item in benchmark_specs(benchmark_dir):
        name = item.get("sourceFilename") or BENCHMARK_FILE[item["id"]]
        yield dict(path=f"benchmarks/{name}", revision=item["revision"], sha256=item["sourceSha256"],
                   url=item.get("sourceDownload") or item["downloadUrl"])


def benchmark_specs(directory):
    for name in ["math-and-code/catalog.json", "chat-and-news/chat-manifest.json"]:
        yield from json.loads((directory / "sources" / name).read_text())


def acquire(cache, inventory, download, hf_cache=False):
    for spec in inventory:
        path = cache / spec["path"]
        if not path.exists() and download:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
                tmp = Path(temp.name)
            try:
                if hf_cache and spec.get("hf_repo"):
                    from huggingface_hub import hf_hub_download
                    cached = hf_hub_download(repo_id=spec["hf_repo"], repo_type="dataset",
                                             revision=spec["revision"], filename=spec["hf_path"])
                    tmp.unlink()
                    tmp.symlink_to(Path(cached).resolve())
                else:
                    request = urllib.request.Request(spec["url"], headers={"User-Agent": "HPML-data-preparation/1"})
                    with urllib.request.urlopen(request, timeout=120) as src, tmp.open("wb") as dst:
                        shutil.copyfileobj(src, dst, length=1024 * 1024)
                if sha_file(tmp) != spec["sha256"]:
                    raise ValueError(f"Downloaded checksum mismatch: {path}")
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
        elif not path.exists() or sha_file(path) != spec["sha256"]:
            raise ValueError(f"Missing or mismatched pinned asset: {path}")


def rows_from(path, columns=None):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=columns):
            yield from batch.to_pylist()
    elif path.suffix == ".json":
        import ijson
        with path.open("rb") as stream:
            yield from ijson.items(stream, "item")
    else:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


def training_rows(cache):
    for i in range(len(SHARDS)):
        shard = f"data/train-{i:05d}-of-00006.parquet"
        for index, row in enumerate(rows_from(cache / "open-perfectblend" / shard, ["source", "conversations"])):
            yield f"{REVISION}/{shard}:{index}", row


def evaluation_files(benchmark_dir, cache):
    for spec in benchmark_specs(benchmark_dir):
        key = spec["id"]
        if "parts" in spec:
            parts = [(v["file"], v["sha256"], v["count"]) for v in spec["parts"].values()]
        else:
            parts = [(spec["file"], spec["comparisonSha256"], spec["comparisonCount"]),
                     (spec["reserveFile"], spec["reserveSha256"], spec["reserveCount"])]
        for name, checksum, count in parts:
            path = benchmark_dir / "inputs" / name
            yield path, checksum, count, "prepared", key
        raw_name = spec.get("sourceFilename") or BENCHMARK_FILE[key]
        # The MBPP file contains rows outside the registered 11..510 test range.
        yield cache / "benchmarks" / raw_name, spec["sourceSha256"], spec["availableCount"], "external", key
    yield benchmark_dir / "inputs/trial-first-three.jsonl", (
        "b5ae4556936743902d455576aa0d71deb9005ac5f28b8b9a1fd4daa49b20fd1c"), 30, "trial", "pilot"


def evaluation_turns(key, kind, row):
    if kind != "external":
        return [x["content"] for x in row["messages"] if x["role"] == "user"]
    if key == "mbpp" and not 11 <= row["task_id"] <= 510:
        return []
    fields = {"gsm8k": "question", "math500": "problem", "aime25": "problem", "humaneval": "prompt",
              "mbpp": "prompt", "livecodebench": "question_content"}
    if key in fields:
        return [row[fields[key]]]
    return [row["prompt"]] if "prompt" in row else row["turns"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--benchmarks", type=Path, help="Also verify the external sources from both benchmark catalogues.")
    parser.add_argument("--download", action="store_true", help="Download missing assets before verification.")
    parser.add_argument("--hf-cache", action="store_true", help="Link verified Hugging Face cache entries for corpus files.")
    args = parser.parse_args()
    acquire(args.cache, artifact_inventory(args.benchmarks), args.download, args.hf_cache)
