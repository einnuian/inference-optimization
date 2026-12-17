"""Measure DeepSpec's requested replies before generation, filtering and truncation."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path

from ..corpus_sources import EXPECTED_ROWS, REVISION, SHARDS, sha_file


def training_mask(n):
    """Reproduce the unstratified Hugging Face train_test_split at seed 42."""
    import numpy as np
    ids = np.random.default_rng(42).permutation(n)
    keep = np.ones(n, dtype=bool)
    keep[ids[:math.ceil(.05 * n)]] = False
    return keep


def tally(root):
    import numpy as np
    import pyarrow.parquet as pq
    counts = []
    roles = Counter()
    for i, sha in enumerate(SHARDS):
        path = root / "data/raw/open-perfectblend/data" / f"train-{i:05d}-of-00006.parquet"
        if sha_file(path) != sha:
            raise ValueError(f"Source checksum mismatch for {path.name}")
        with pq.ParquetFile(path) as source:
            leaf, = [c.path for c in (source.schema.column(k) for k in range(len(source.schema)))
                     if c.path.startswith("conversations.") and c.path.endswith(".from")]
            for b in source.iter_batches(batch_size=16384, columns=[leaf]):
                for messages in b.column(0).to_pylist():
                    labels = [m["from"] for m in messages]
                    roles.update(labels)
                    counts.append(labels.count("human"))
        print("Counted", path.name, len(counts))
    if len(counts) != EXPECTED_ROWS or min(counts) == 0:
        raise ValueError(f"Unexpected source rows or roles: {len(counts)}, {roles}")
    mask = training_mask(len(counts))
    a = np.asarray(counts)
    return dict(revision=REVISION, seed=42, test_fraction=.05, roles=dict(roles),
                train_rows=int(mask.sum()), train_reply_requests=int(a[mask].sum()),
                eval_reply_requests=int(a[~mask].sum()), total_reply_requests=int(a.sum()))


def stage_public(cache):
    from huggingface_hub import hf_hub_download
    from ..acquire_released import verify_file
    import pyarrow.parquet as pq

    pins = json.loads(Path(__file__).with_name("public_sampled.json").read_text())

    def download(name):
        file = Path(hf_hub_download(pins["id"], name, revision=pins["revision"], repo_type="dataset",
                                    cache_dir=cache, token=False))
        verify_file(file, pins["files"][name])
        with pq.ParquetFile(file) as p:
            print("Verified", name, p.metadata.num_rows, p.schema.names)
            row = next(p.iter_batches(batch_size=1)).to_pylist()[0]
            print(name, "ID type", type(row["id"]).__name__, "turn roles",
                  [m["role"] for m in row["conversations"]][:6])
        return name, str(file)

    with ThreadPoolExecutor(max_workers=2) as pool:
        return dict(pool.map(download, sorted(pins["files"])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        public = pool.submit(stage_public, args.out / "cache")
        stats = tally(args.root)
        print(json.dumps(stats, sort_keys=True))
        (args.out / "scale.json").write_text(json.dumps(stats, indent=2) + "\n")
        paths = public.result()
        (args.out / "staged.json").write_text(json.dumps(paths, indent=2) + "\n")


if __name__ == "__main__":
    main()
