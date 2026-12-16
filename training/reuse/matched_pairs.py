"""Pair full-vocabulary chains and audit shared starts against the recorded answers."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
import os
from pathlib import Path
import re

from ..candidate_retention import sha_file, write_json
from .artifacts import digest, read
from .cpu_quality import FROZEN
from .depth_pairs import summarize
from .full_grid import SHARDS, streams
from .leaf_report import resample
from .matched_calls import PROTOCOL, STEP, audit
from .paired import export
from .quality_cases import study
from .route_inputs import verified_part
from .verified_arms import MATCH, students

SOURCE = "3aec0f842275efba8546050940f3cf12376b4c7f"
ORDER = ("local-dspark", "local-dflash", "matched-2304", "matched-4608", "plain-512", "read-64")
VIEWS = ("route", "common")


def inspect(i, prompt, answer, row, details):
    """Check every decision before releasing any counts."""
    t = row["teacher"]
    delta = t["departures"]
    if (set(details) != set(MATCH) or set(row["totals"]) != set(MATCH) or
            row["index"] != i or row["length"] != len(answer) or
            row["prompt"] != digest(prompt) or row["answer"] != digest(answer) or
            not re.fullmatch("[0-9a-f]{64}", t["choices"]) or
            sorted(set(delta)) != delta or not set(delta) <= set(range(len(answer))) or
            (t["choices"] == digest(answer)) != (not delta)):
        raise ValueError("Unexpected model, Qwen decision or supplied history")
    out = []
    for method in ORDER:
        logs = details[method]
        if set(logs) != set(VIEWS) or set(row["totals"][method]) != set(VIEWS):
            raise ValueError("Missing chain or common-prefix evidence")
        for mode in VIEWS:
            trace = logs[mode]
            if any(type(token) is not int or not 0 <= token < 151936
                   for x in trace for token in x["guesses"]):
                raise ValueError("Invalid draft token ID")
            counts = audit(trace, answer, fixed=mode == "common")
            if counts != row["totals"][method][mode]:
                raise ValueError("Reconstructed counts differ")
            if counts["hits"] != sum(counts[f"matched{k}"] for k in range(1, 8)):
                raise ArithmeticError("Missing survival count")
            out.append(dict(prompt=i, stratum=i%4, length=len(answer), teacher_changes=len(delta),
                            model=method, view=mode, **counts))
        if logs["route"][0] != logs["common"][0]:
            raise ValueError("The first proposal changed")
    return out


def load(args):
    pairs = streams(study(args))
    hashes, _ = students(args, "p1")
    if set(ORDER) != set(hashes):
        raise ValueError("Unregistered student")
    expected = dict(study=FROZEN, release=SOURCE, trial=PROTOCOL, stride=STEP, hashes=hashes, threads=16)
    all_rows, receipts, teachers = [], [], {}
    for shard in range(SHARDS):
        part = args.chains/f"part-{shard:02}"
        ids = list(range(shard, len(pairs), SHARDS))
        rec, rows = verified_part(part, "chains.jsonl", len(ids))
        sig = rec["signature"]
        if rec["indices"] != ids or any(sig[k] != v for k, v in expected.items()):
            raise ValueError("Different model, release, study or threading")
        receipts.append(rec)
        for i, row in zip(ids, rows, strict=True):
            path = part/f"{i:02}.json"
            if row["signature"] != sig or row["sha256"] != sha_file(path):
                raise ValueError("The model configuration or the proposals changed")
            all_rows += inspect(i, *pairs[i], row, read(path))
            teachers[i] = row["teacher"]
    return sorted(all_rows, key=lambda r: (r["prompt"], r["model"], r["view"])), receipts, teachers


def reports(rows):
    """Use whole questions as paired observations for all contrasts."""
    ids = range(24)
    keys = {(i, model, mode) for i in ids for model in ORDER for mode in VIEWS}
    data = {(int(r["prompt"]), r["model"], r["view"]): r for r in rows}
    if len(rows) != len(keys) or set(data) != keys:
        raise ValueError("Expected both views of every question for all six chains")
    for i in ids:
        panel = [data[i, m, v] for m in ORDER for v in VIEWS]
        n = int(panel[0]["length"])
        for row in panel:
            if (int(row["length"]) != n or int(row["stratum"]) != i%4 or
                    int(row["teacher_changes"]) != int(panel[0]["teacher_changes"])):
                raise ValueError("Changed panel")
            common = row["view"] == "common"
            rounds = int(row["rounds"])
            if (not 1 <= rounds < n or (common and rounds != (n-2)//STEP+1)
                    or (not common and int(row["advance"]) != n-1)):
                raise ValueError("Incomplete route")
            for k in range(1, 8):
                matched, eligible = (int(row[f"{field}{k}"]) for field in ("matched", "eligible"))
                if (not 0 <= matched <= eligible <= rounds or
                        common and eligible != max(0, (n-1-k)//STEP+1) or
                        k > 1 and matched > int(row[f"matched{k-1}"])):
                    raise ValueError("Inconsistent match counts")
    weights = resample([i%4 for i in ids])
    totals, pairs = [], []
    for m in ORDER:
        for v in VIEWS:
            sums = Counter()
            for i in ids:
                sums.update({k: int(n) for k, n in data[i, m, v].items()
                             if k not in ("prompt", "stratum", "model", "view")})
            totals.append(dict(model=m, view=v, questions=len(ids), **sums,
                               hits_per_start=sums["hits"]/sums["rounds"]))
    for a, b in combinations(ORDER, 2):
        counts = [[int(data[i, m, "route"]["rounds"]) for i in ids] for m in (a, b)]
        pairs.append(summarize(dict(before=a, after=b), *counts, weights))
    return totals, pairs


def main():
    parser = argparse.ArgumentParser()
    for k in ("root", "study", "reference", "match", "chains", "out"):
        parser.add_argument("--"+k, type=Path, required=True)
    args = parser.parse_args()
    rows, receipts, teachers = load(args)
    totals, pairs = reports(rows)
    args.out.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, values in (("questions", rows), ("totals", totals), ("comparisons", pairs)):
        dest = args.out/(name+".csv")
        dest.write_text(export(values))
        files[name] = dict(sha256=sha_file(dest), rows=len(values))
    write_json(args.out/"complete.json", dict(source=receipts, teachers=teachers, files=files,
               job=os.environ["SLURM_JOB_ID"], release=os.environ["REUSE_COMMIT"]))
    print(export(totals), end="")


if __name__ == "__main__":
    main()
