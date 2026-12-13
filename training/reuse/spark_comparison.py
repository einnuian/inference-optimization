"""Replay all DSpark rules from one proposal per prefix, checking both earlier runs."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..candidate_retention import sha_file
from ..native_export_contract import TARGET
from .artifacts import digest, read
from .discount import RULES
from .mixed_ranking import IDENTITY_FIELDS, RECEIPTS, load
from .paired import export
from .ranking_bounds import minimum
from .spark_table import BOUNDS, routes
from .summarize import checked_lines
from .transfer_probe import CAP, EXPECTED, limits
from .transfer_summary import WEIGHTS, changes
from .validation_sample import EXPECTED_INPUTS, EXPECTED_ROWS, SIZE

RELEASE = "ad9f18bbcd7c9413423e494fe053b83b2cda217c"
LOOKUP = tuple(limits(11))
TREES = tuple(k for k in BOUNDS if k != "chain")


def half(folder, parity):
    part = ("even", "odd")[parity]
    meta = read(folder/"complete.json")
    expected = dict(release=RELEASE, teacher=TARGET, dspark=WEIGHTS["dspark"], part=part, cap=CAP,
                    prompts=EXPECTED_INPUTS, sample=EXPECTED_ROWS, torch="2.9.1+cu126", threads=16,
                    answers=EXPECTED[part], earlier=RECEIPTS[parity], later=RECEIPTS[parity+2],
                    sha256=sha_file(folder/"progress.jsonl"))
    if meta != expected:
        raise ValueError("Changed model, implementation, earlier run or output")
    records = checked_lines(folder/"progress.jsonl", meta["sha256"])
    if ([x["index"] for x in records] != list(range(parity, SIZE, 2))
            or digest([x["answer"] for x in records]) != EXPECTED[part]):
        raise ValueError("Changed answers or parity")
    return records


def bounds(table, counts):
    """Full-step lower bounds given advance lengths at every prefix."""
    def best(rules):
        return minimum([[r[k] for k in rules] for r in table]) if table else 0

    out = dict(best_one=min(counts[k] for k in TREES), ranking=best(RULES),
               lookup=best(LOOKUP), either=best(TREES))
    if not (out["either"] <= out["ranking"] <= min(counts[k] for k in RULES)
            and out["either"] <= out["lookup"] <= min(counts[k] for k in LOOKUP)
            and out["either"] <= out["best_one"]):
        raise ValueError("Incompatible forecast and observed calls")
    return out


def one(old, new, common):
    if (any(old[k] != new[k] or old[k] != common[k] for k in IDENTITY_FIELDS)
            or set(common) != set(IDENTITY_FIELDS) | {"advances"}):
        raise ValueError("Changed input, answer or token count")
    table = common["advances"]
    paths = routes(table, common["length"])
    counts = {k: len(v) for k, v in paths.items()}
    out = dict(case=old["index"]+1, output_tokens=old["length"], stopped=int(old["stopped"]),
               **counts, **bounds(table, counts))
    for prefix, prior, rules in (("lookup", old, LOOKUP), ("ranking", new, ("chain", *RULES))):
        before = prior["paths"]["dspark"]
        if set(before) != set(rules):
            raise ValueError("Earlier study lacks a named policy")
        for rule in rules:
            out[f"same_{prefix}_{rule}"] = int(paths[rule] == before[rule])
    return out


def study(folders):
    if len(folders) != 6:
        raise ValueError("Expected four earlier runs and the two all-prefix tables")
    old, new = load(folders[:4])
    a, b = (half(f, p) for p, f in enumerate(folders[4:]))
    joined = [r for pair in zip(a, b, strict=True) for r in pair]
    return [one(*triple) for triple in zip(old, new, joined, strict=True)]


def paired(records):
    if [r["case"] for r in records] != list(range(1, SIZE+1)):
        raise ValueError("Require the same complete ordered panel")
    pairs = [(base, arm) for base in ("chain", "original") for arm in TREES if base != arm]
    draws = np.random.default_rng(20261213).multinomial(SIZE, [1/SIZE]*SIZE, size=10000)
    return changes(records, pairs, draws)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", type=Path, nargs=6)
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    records = study(args.folders)
    print(export(paired(records) if args.paired else records), end="")
