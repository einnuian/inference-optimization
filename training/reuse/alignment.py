"""Check stored Qwen answers against the frozen teacher on two training pools."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
import os
from pathlib import Path
import random

import torch

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .artifacts import digest, read, snapshot, target_model
from .pilot import append
from .supervision import validation_cut
from .train import DATA_SHA, check_data

PUBLIC_SHA = "c21539ed6cacd36fd970acf5d44af9441832440ea846d5c650a9f699770d3cb8"
PRODUCER = "57c672c53998a5db520059dd62f34984c2b369a1"


class ExtraRows:
    """Leave public answers in their own file and retain the upstream provenance."""
    def __init__(self, pool, forbidden):
        self.path = pool/"candidates.jsonl"
        m = read(pool/"receipt.json")
        p = read(Path(__file__).with_name("public_greedy.json"))
        if (m["pool_sha256"] != PUBLIC_SHA or sha_file(self.path) != PUBLIC_SHA
                or m["release"] != PRODUCER or m["data"] != DATA_SHA
                or m["source"] != p["id"] or m["revision"] != p["revision"]
                or m["tokenizer_revision"] != TARGET or m["retained"] != 55936):
            raise ValueError("Public answer receipt changed")
        self.offsets, self.groups, self.sources = [], set(), []
        self.lengths = []
        tokens = 0
        with self.path.open("rb") as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                r = json.loads(line)
                g = r["group_id"]
                if g in forbidden or g in self.groups:
                    raise ValueError("Public group overlap")
                self.offsets.append(offset)
                self.groups.add(g)
                self.sources.append(r["source"])
                self.lengths.append(len(r["completion_ids"]))
                tokens += len(r["completion_ids"])
        if len(self) != m["retained"] or tokens != m["completion_tokens"] or Counter(self.sources) != m["sources"]:
            raise ValueError("Public counts changed")
        self.stream = self.path.open("rb")

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, i):
        self.stream.seek(self.offsets[i])
        return json.loads(self.stream.readline())

    def close(self):
        self.stream.close()


def sample(local, public, n=128, seed=6407):
    """Pair source categories across pools. Every observation uses a different group."""
    rng = random.Random(seed)
    choices = defaultdict(list)
    seen = set()
    for i in rng.sample(range(len(local)), len(local)):
        row = local[i]
        if row["turn_index"] not in (1, 2) or row["group_id"] in seen:
            continue
        seen.add(row["group_id"])
        choices[row["source"]].append(i)
    pairs = []
    for j in rng.sample(range(len(public)), n):
        key = public[j]["source"]
        if not choices[key]:
            raise ValueError(f"Too few matching first turns for {key}")
        pairs.append((choices[key].pop(), j))
    return pairs


def result(actual, logits):
    if logits.ndim != 2 or not 1 <= len(actual) == logits.size(0) <= 7 or not torch.isfinite(logits).all():
        raise ValueError("Invalid teacher window")
    correct = (logits.argmax(-1) == logits.new_tensor(actual, dtype=torch.long))
    hits = int(correct.int().cumprod(0).sum())
    return dict(length=len(actual), first=int(correct[0]), consecutive=hits, matches=int(correct.sum()))


def summarize(batch):
    summary = {}
    for name in ("public", "local"):
        rows = [item[name] for item in batch]
        groups = {r["group"] for r in rows}
        if len(rows) != len(groups) or not rows:
            raise ValueError("Expected different groups")
        stats = {}
        for k in range(1, 8):
            eligible = [r for r in rows if r["length"] >= k]
            stats[str(k)] = [sum(r["consecutive"] >= k for r in eligible), len(eligible)]
        summary[name] = dict(prefix=stats, matches=sum(r["matches"] for r in rows),
                             positions=sum(r["length"] for r in rows))
    return summary


@torch.inference_mode()
def audit(args, local, public):
    pairs = sample(local, public)
    print("Selected", len(pairs), Counter(public[j]["source"] for _, j in pairs), flush=True)
    net = target_model(snapshot(args.root), device="cpu", disable_mmap=True)
    items = []
    output = args.out/"alignment.jsonl"
    with output.open("x") as stream:
        for i, j in pairs:
            item = {}
            for name, row, idx in [("local", local[i], i), ("public", public[j], j)]:
                cut, = validation_cut(row, idx)
                prefix, answer = row["prompt_ids"], row["completion_ids"]
                actual = answer[cut:cut+7]
                ids = torch.tensor([prefix+answer[:cut+len(actual)-1]])
                h = net.model(input_ids=ids, use_cache=False).last_hidden_state[0, -len(actual):]
                logits = net.get_output_embeddings()(h)
                item[name] = dict(group=digest(row["group_id"]), cut=cut, **result(actual, logits))
            item["source"] = public[j]["source"]
            append(stream, item)
            items.append(item)
            if len(items) % 16 == 0:
                print(len(items), summarize(items), flush=True)
    write_json(args.out/"study.json", dict(release=os.environ["REUSE_COMMIT"], target=TARGET,
               local=DATA_SHA, public=PUBLIC_SHA, combined=sha_file(output), pairs=digest(pairs),
               torch=str(torch.__version__), summary=summarize(items)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    data = args.root/"data/local-round1"
    with closing(RegeneratedRows(data/"train.jsonl", split="train", revision=TARGET)) as local, \
            closing(RegeneratedRows(data/"validation-selection.jsonl",
                                    split="validation_selection", revision=TARGET)) as valid:
        check_data(data, local, valid)
        with closing(ExtraRows(args.pool, local.groups | valid.groups)) as public:
            audit(args, local, public)


if __name__ == "__main__":
    main()
