"""Freeze an additional GSM8K comparison without reading any model outputs or answer keys."""
from __future__ import annotations

import csv
import hashlib

from ..candidate_retention import sha_file
from .artifacts import digest, read
from .heldout import BANDS, CAP, inventory
from .heldout_keys import PANEL, RECEIPT
from .math_panel import normalize, spans, tokenize
from .native_panel import LIMIT

PROTOCOL = "golem-gsm8k-v1"
COUNT = 96
HISTORY = {
    "qwen3-heldout-a100/gsm8k-a100.csv":
        "fdad3f8af86fde863c6a24d13378c0d6607f11c1785b0f41c95d4a1fc33fb678",
    "qwen3-heldout192-a100/gsm8k-96-a100.csv":
        "fcc099a231f231a496cf3f5d79e6d08949dfcc4d8b6a5982d68d29c8c01ae532",
    "qwen3-concurrent-a100/concurrent-a100-requests.csv":
        "a002a75f73ba1fa89973c47466cfaddbcab93842adbf7916308e8c8ea23991fe",
}
# GPU jobs stage the training code alone. The grading host independently
# reconstructs this union from all three checked-in measurement files.
A100 = frozenset(f"gsm8k/test/{n}" for n in (
    24, 50, 61, 70, 75, 102, 115, 120, 122, 142, 144, 151, 155, 175, 176, 187, 190, 203, 209, 229,
    243, 246, 265, 269, 274, 284, 288, 299, 307, 318, 322, 327, 345, 352, 357, 368, 376, 380,
    390, 394, 410, 424, 428, 442, 453, 454, 456, 464, 469, 480, 485, 490, 491, 494, 503, 507,
    511, 514, 518, 565, 567, 577, 586, 588, 592, 619, 621, 625, 628, 631, 642, 680, 683, 691,
    700, 709, 755, 761, 788, 794, 798, 808, 817, 823, 826, 833, 854, 863, 873, 874, 878, 882,
    904, 946, 951, 960, 977, 987, 1018, 1033, 1049, 1051, 1060, 1062, 1065, 1069, 1080, 1084,
    1089, 1090, 1094, 1095, 1127, 1165, 1171, 1172, 1197, 1205, 1218, 1227, 1238, 1252, 1275,
    1287, 1317))


def verify_history(results):
    ids = set()
    for name, checksum in HISTORY.items():
        path = results/name
        if sha_file(path) != checksum:
            raise ValueError("Changed A100 comparison record")
        with path.open(newline="") as stream:
            ids.update(r["prompt_id"] for r in csv.DictReader(stream)
                       if r["prompt_id"].startswith("gsm8k/test/"))
    if ids != A100:
        raise ValueError("Changed set of previously measured questions")


def protected(receipt):
    if sha_file(receipt) != RECEIPT:
        raise ValueError("Changed original 192-request split")
    data = read(receipt)["identity"]
    if digest(data["items"]) != PANEL or data["panel"] != PANEL:
        raise ValueError("Unexpected frozen request selection")
    rejected = data["exclusions"]
    if set(rejected) != {"mixed", "math", "train", "validation", "public"}:
        raise ValueError("Missing prior exclusion list")
    keep = {row["id"] for row in data["items"]}
    if len(keep) != 192:
        raise ValueError("Incomplete protected selection")
    return keep, set().union(*rejected.values())


def select(rows, keep, rejected):
    """Take 24 questions per length band in a stable hash order."""
    if not (keep | rejected) <= rows.keys():
        raise ValueError("Unknown item in original split")
    candidates = {k: r for k, r in rows.items() if r.task == "gsm8k" and not r.reserve}
    blocked = keep | rejected | A100
    texts = [normalize(rows[k].bare()) for k in sorted(blocked & rows.keys())]
    seen = {w for s in texts for w in spans(s)}
    buckets = [[] for _ in BANDS]

    def order(k):
        return hashlib.sha256(f"{PROTOCOL}/{k}".encode()).digest(), k
    for k in sorted(candidates.keys()-blocked, key=order):
        r = candidates[k]
        bucket = buckets[BANDS.index(r.group)]
        if len(bucket) == COUNT//4:
            continue
        bare = normalize(r.bare())
        words = set(spans(bare))
        if not words.isdisjoint(seen) or any(s in bare or bare in s for s in texts):
            continue
        seen.update(words)
        texts.append(bare)
        bucket.append(k)
    if any(len(b) != COUNT//4 for b in buckets):
        raise ValueError("Insufficient independent questions in a length band")
    return [k for batch in zip(*buckets, strict=True) for k in batch]


def build(benchmarks, receipt, tok):
    rows = inventory(benchmarks/"inputs")
    keep, rejected = protected(receipt)
    labels = select(rows, keep, rejected)
    ids = [tokenize(tok, rows[k].message) for k in labels]
    if (len({tuple(x) for x in ids}) != COUNT or
            any(not 1 <= len(x) <= LIMIT-CAP-32 for x in ids)):
        raise ValueError("Duplicate or oversized input in the fixed selection")
    return dict(count=COUNT, labels=labels, inputs=ids, cap=CAP, overlap=RECEIPT,
                selection=dict(protocol=PROTOCOL, history=digest(HISTORY), a100=len(A100),
                               protected=len(keep), excluded=len(rejected),
                               questions=digest(labels), tokens=digest(ids)))
