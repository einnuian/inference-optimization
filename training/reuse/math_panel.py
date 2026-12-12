"""Freeze a separate, scored GSM8K development panel before generating any answers."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .alignment import ExtraRows, PUBLIC_SHA
from .artifacts import PANEL, PANEL_SHA, digest, read, snapshot
from .train import DATA_SHA, check_data

REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
SOURCE = "https://raw.githubusercontent.com/openai/grade-school-math/"+REVISION+"/grade_school_math/data/train.jsonl"
SOURCE_SHA = "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"
FROZEN = (6334, 1984, 900, 3376, 3519, 3456, 951, 3068, 1805, 1788, 2389, 4907, 1311, 742, 5814, 4592,
          2960, 3160, 1371, 6767, 2527, 15, 4628, 5994, 2927, 4427, 6402, 1822, 843, 540, 4909, 4299)
SUFFIX = "\n\nShow your reasoning. Put your final answer inside \\boxed{}."
CAP = 2048
CAPACITY = 2304
POLICY = "hpml-math-v1"


def selected(rows):
    """Draw eight records per question-length quartile by a fixed hash of the row index."""
    n = len(rows)
    order = sorted(range(n), key=lambda i: (len(rows[i]["question"]), i))
    def key(i):
        return hashlib.sha256(f"{POLICY}/{i}".encode()).digest()
    lists = [sorted(order[q*n//4:(q+1)*n//4], key=key)[:8] for q in range(4)]
    return tuple(i for pack in zip(*lists) for i in pack)


def number(s):
    value = s.strip()
    if not re.fullmatch(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?", value):
        return None
    return Decimal(value.replace(",", ""))


def score(text, reference, stopped):
    """Give credit only for a complete response whose last box holds the correct number."""
    if number(reference) is None:
        raise ValueError("Missing numeric label")
    if not stopped:
        return "capped"
    chunks = re.split(r"\\boxed\s*", text)
    if len(chunks) < 2:
        return "no_box"
    match = re.match(r"\{([^{}]*)\}", chunks[-1])
    value = number(match[1]) if match else None
    if value is None:
        return "invalid_box"
    return "correct" if value == number(reference) else "wrong"


def grade(tokenizer, ids, eos, reference, cap=CAP):
    if not ids or len(ids) > cap or any(t in eos for t in ids[:-1]):
        raise ValueError("Invalid completion")
    stopped = ids[-1] in eos
    if not stopped and len(ids) != cap:
        raise ValueError("Response ends before the cap without EOS")
    text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return score(text, reference, stopped)


def normalize(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def questions(source):
    if sha_file(source) != SOURCE_SHA or sha_file(PANEL) != PANEL_SHA:
        raise ValueError("Unexpected question source")
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    if len(rows) != 7473 or selected(rows) != FROZEN:
        raise ValueError("Changed sample or split")
    return [rows[k] for k in FROZEN]


@dataclass(frozen=True)
class Item:
    index: int
    ids: list[int]
    gold: str


def tokenize(tokenizer, question):
    return list(tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=True,
                return_dict=False, add_generation_prompt=True, enable_thinking=False))


def encode(tokenizer, rows):
    out = []
    for i, row in enumerate(rows):
        ids = tokenize(tokenizer, row["question"]+SUFFIX)
        if not 1 <= len(ids) <= CAPACITY-CAP-16:
            raise ValueError("Math request exceeds the shared capacity")
        _, separator, gold = row["answer"].rpartition("#### ")
        if not separator or number(gold) is None:
            raise ValueError("Missing source answer")
        out.append(Item(i, ids, gold.strip()))
    if len({tuple(x.ids) for x in out}) != len(out):
        raise ValueError("Duplicate tokenized question")
    return out


def scan(tokenizer, rows, texts):
    """Detect exact normalized question substrings in both sides of each training turn."""
    count = Counter()
    pattern = re.compile("|".join(map(re.escape, texts)))
    for start in range(0, len(rows), 256):
        batch = [rows[i] for i in range(start, min(start+256, len(rows)))]
        for key in ("prompt_ids", "completion_ids"):
            for text in tokenizer.batch_decode([x[key] for x in batch], skip_special_tokens=True,
                                                clean_up_tokenization_spaces=False):
                count[key] += int(pattern.search(normalize(text)) is not None)
    return dict(count)


def receipt(items):
    return dict(policy=POLICY, source=SOURCE_SHA, indices=FROZEN, teacher=TARGET, data=DATA_SHA,
                supplemental=PUBLIC_SHA, panel=PANEL_SHA, cap=CAP, capacity=CAPACITY,
                lengths=[len(x.ids) for x in items], ids_sha=digest([x.ids for x in items]),
                scorer=sha_file(Path(__file__)))


def verified(root, tok, study):
    items = encode(tok, questions(root/"research-reuse-dec12/inputs/gsm-train.jsonl"))
    original = read(study/"panel.json")
    if digest(original["identity"]) != digest(receipt(items)) or original["status"] != "passed":
        raise ValueError("Different questions, scoring code or overlap status")
    return items


def main():
    p = argparse.ArgumentParser()
    for arg in ("root", "pool", "out"):
        p.add_argument("--"+arg, type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    from transformers import AutoTokenizer
    path = snapshot(args.root)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    q = questions(args.root/"research-reuse-dec12/inputs/gsm-train.jsonl")
    items = encode(tok, q)
    texts = [normalize(row["question"]) for row in q]
    if len(set(texts)) != 32:
        raise ValueError("Duplicate normalized questions")
    dev = [normalize(m["content"]) for r in read(PANEL)["rows"] for m in r["messages"]]
    hits = {"previous": {"questions": sum(any(t in d for d in dev) for t in texts)}}
    sizes = {}
    base = args.root/"data/local-round1"
    with closing(RegeneratedRows(base/"train.jsonl", split="train", revision=TARGET)) as a, \
            closing(RegeneratedRows(base/"validation-selection.jsonl", split="validation_selection",
                                    revision=TARGET)) as b:
        check_data(base, a, b)
        with closing(ExtraRows(args.pool, a.groups | b.groups)) as c:
            for key, rows in [("train", a), ("validation", b), ("public", c)]:
                hits[key] = scan(tok, rows, texts)
                sizes[key] = len(rows)
                print("SCAN", key, len(rows), hits[key], flush=True)
    ok = all(not any(result.values()) for result in hits.values())
    write_json(args.out/"panel.json", dict(identity=receipt(items), overlaps=hits,
               sizes=sizes, status="passed" if ok else "overlap"))
    if not ok:
        raise ValueError("At least one development question appeared earlier")
    print("Frozen", len(items), min(map(lambda r: len(r.ids), items)), max(len(r.ids) for r in items))


if __name__ == "__main__":
    main()
