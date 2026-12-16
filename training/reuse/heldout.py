"""Freeze test inputs before generating any model answers or opening answer keys."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .alignment import ExtraRows, PUBLIC_SHA
from .artifacts import PANEL, PANEL_SHA, digest, read, snapshot
from .math_panel import CAP, SUFFIX, Overlap, normalize, questions, scan, tokenize
from .train import DATA_SHA, check_data

PROTOCOL = "heldout-qwen3-v1"
CODE = "Continue the Python code below. Return only the missing code, with its original indentation.\n\n"
SOURCES = {
    "gsm8k-primary.jsonl": "892880c316dcee6f66bb3efe2469fd7dbd9fd2b4a8822a8c81d3461cad4d27a8",
    "gsm8k-reserve.jsonl": "46c702d82ac1d3a44b4ad3e66189c67568ea39c4675ae33ed30c1ebacdcd2044",
    "humaneval-primary.jsonl": "22b58279e640a95594bc0ad3b958320150a4a1b30ff936aaf0d50969450dab1d",
    "humaneval-reserve.jsonl": "08ce31edbc629903b86155f4b81ba9d393fc4bddb0233908f31ebe2eb0e92a8e",
    "mt-bench.comparison.jsonl": "552e752641b9cf19a7d42b839b0293cd8b0e55dcf2f92b8a960a673d0b2bbce0",
    "mt-bench.reserve.jsonl": "491b8b55800ae11c9d010370c385fa20e973df6a4546bcc938990e0757534904",
}
BANDS = tuple(f"Prompt length band {i}" for i in range(1, 5))
CATEGORIES = ("coding", "extraction", "humanities", "math", "reasoning", "roleplay", "stem", "writing")
QUOTAS = {"gsm8k": (BANDS, 24), "humaneval": (BANDS, 12), "mt-bench": (CATEGORIES, 6)}
PRIOR = {"gsm8k/test/0", "gsm8k/test/1", "gsm8k/test/2", "HumanEval/0", "HumanEval/1", "HumanEval/2"}


@dataclass(frozen=True)
class Request:
    id: str
    task: str
    group: str
    reserve: bool
    message: str

    def bare(self):
        if self.task == "gsm8k":
            if not self.message.endswith(SUFFIX):
                raise ValueError("Missing answer instruction")
            return self.message.removesuffix(SUFFIX)
        if self.task == "humaneval":
            if not self.message.startswith(CODE):
                raise ValueError("Missing completion instruction")
            return self.message.removeprefix(CODE)
        return self.message


def inventory(folder):
    rows = {}
    seen = set()
    for file, expected in SOURCES.items():
        path = folder/file
        if sha_file(path) != expected:
            raise ValueError(f"Changed benchmark input {file}")
        task, = [k for k in QUOTAS if file.startswith(k)]
        for line in path.read_text().splitlines():
            obj = json.loads(line)
            msg, = obj["messages"]
            group = obj["stratum"] if task == "mt-bench" else obj["group"]
            r = Request(obj["id"], task, group, "reserve" in file, msg["content"])
            key = normalize(r.bare())
            if (set(msg) != {"role", "content"} or msg["role"] != "user" or not key
                    or group not in QUOTAS[task][0] or r.id in rows or key in seen):
                raise ValueError("Duplicate or invalid prompt")
            seen.add(key)
            rows[r.id] = r
    if Counter(r.task for r in rows.values()) != {"gsm8k": 1311, "humaneval": 156, "mt-bench": 69}:
        raise ValueError("Incomplete prepared benchmark collection")
    return rows


def order(r):
    return r.reserve, hashlib.sha256((PROTOCOL+"/"+r.id).encode()).hexdigest(), r.id


def choose(rows, blocked):
    """Prefer unused comparison prompts within each stratum, then its reserve.

    An interleaved round covers each stratum once. The same order forms
    groups of four in both repeats of the concurrent serving experiment.
    """
    if not set(blocked) <= rows.keys():
        raise ValueError("Unknown blocked ID")
    pool = defaultdict(list)
    for r in rows.values():
        if r.id not in blocked:
            pool[r.task, r.group].append(r)
    chosen = {}
    for task, (groups, n) in QUOTAS.items():
        strata = [sorted(pool[task, g], key=order) for g in groups]
        counts = [min(n, len(s)) for s in strata]
        if task != "mt-bench" and min(counts) < n:
            missing = dict(zip(groups, counts, strict=True))
            raise ValueError(f"Length band shortfall for {task}: {missing}")
        # Only MT-Bench has a finite category reserve. Rotate any vacancies
        # among the least represented categories and retain original labels.
        while sum(counts) < n*len(groups):
            available = [i for i, s in enumerate(strata) if counts[i] < len(s)]
            if not available:
                raise ValueError(f"Insufficient screened inputs for {task}")
            j = min(available, key=lambda i: (counts[i], order(strata[i][counts[i]]), i))
            counts[j] += 1
        chosen[task] = [s[j].id for j in range(max(counts))
                        for s, count in zip(strata, counts, strict=True) if j < count]
    return chosen


def prior(root, matcher):
    q = questions(root/"research-reuse-dec12/inputs/gsm-train.jsonl")
    dev = [m["content"] for r in read(PANEL)["rows"] for m in r["messages"]]
    previous = set().union(*(matcher.match(s) for s in dev))
    if not PRIOR <= previous:
        raise ValueError("The prompt audit missed a known development match")
    return dict(mixed=sorted(previous), math=sorted(set().union(*(matcher.match(r["question"]) for r in q.values()))))


def identity(rows, blocked, tokenizer):
    excluded = set().union(*blocked.values())
    selected = choose(rows, excluded)
    items, seen = [], set()
    for task, keys in selected.items():
        for k in keys:
            r = rows[k]
            ids = tokenize(tokenizer, r.message)
            if not 1 <= len(ids) <= 8192-CAP-32 or tuple(ids) in seen or r.task != task:
                raise ValueError("Duplicate input or invalid context")
            items.append(dict(id=k, task=task, group=r.group, reserve=r.reserve,
                              content=digest(r.message), ids=ids))
            seen.add(tuple(ids))
    return dict(protocol=PROTOCOL, target=TARGET, data=DATA_SHA, supplemental=PUBLIC_SHA,
                mixed=PANEL_SHA, sources=SOURCES, cap=CAP, exclusions=blocked,
                order=selected, items=items, panel=digest(items))


def verified(root, tokenizer, out, expected):
    """Reconstruct prompt selection and tokens using an externally pinned receipt."""
    if sha_file(out/"panel.json") != expected:
        raise ValueError("The frozen panel changed")
    receipt = read(out/"panel.json")
    blocked = receipt["identity"]["exclusions"]
    if set(blocked) != {"mixed", "math", "train", "validation", "public"}:
        raise ValueError("Incomplete exclusion evidence")
    rows = inventory(root/"benchmarks/inputs")
    data = identity(rows, blocked, tokenizer)
    if data != receipt["identity"]:
        raise ValueError("The prompt selection or tokens changed")
    return data


def main():
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser()
    for name in ("root", "pool", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(snapshot(args.root), local_files_only=True, trust_remote_code=False)
    rows = inventory(args.root/"benchmarks/inputs")
    matcher = Overlap({k: {"question": r.bare()} for k, r in rows.items()})
    blocked = prior(args.root, matcher)
    print("Prior matches", {k: len(x) for k, x in blocked.items()}, flush=True)
    counts, sizes = {}, {}
    base = args.root/"data/local-round1"
    with closing(RegeneratedRows(base/"train.jsonl", split="train", revision=TARGET)) as a, \
            closing(RegeneratedRows(base/"validation-selection.jsonl",
                                    split="validation_selection", revision=TARGET)) as b:
        check_data(base, a, b)
        with closing(ExtraRows(args.pool, a.groups | b.groups)) as c:
            for name, dataset in (("train", a), ("validation", b), ("public", c)):
                counts[name], blocked[name] = scan(tok, dataset, matcher)
                sizes[name] = len(dataset)
                print(name, sizes[name], counts[name], len(blocked[name]), flush=True)
    data = identity(rows, blocked, tok)
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out/"panel.json"
    write_json(path, dict(identity=data, counts=counts, sizes=sizes))
    signature = sha_file(path)
    verified(args.root, tok, args.out, signature)
    for task, ks in data["order"].items():
        print(task, Counter(rows[k].group for k in ks), "reserve", sum(rows[k].reserve for k in ks))
    print("FROZEN", data["panel"], signature)


if __name__ == "__main__":
    main()
