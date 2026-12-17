"""Export verified trajectory and alignment counts, without text or token IDs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

from ..candidate_retention import sha_file
from ..native_export_contract import TARGET
from .alignment import DATA_SHA, PUBLIC_SHA, summarize
from .artifacts import PANEL, PANEL_SHA, read
from .extension import visits
from .grid import PASS_SHA
from .transfer import additional


def read_rows(path, sha):
    if sha_file(path) != sha:
        raise ValueError("Changed per-prompt measurements")
    return [json.loads(line) for line in path.read_text().splitlines()]


def alignment(folder):
    m = read(folder/"study.json")
    rows = read_rows(folder/"alignment.jsonl", m["combined"])
    if (m["target"] != TARGET or m["local"] != DATA_SHA or m["public"] != PUBLIC_SHA
            or len(rows) != 128 or summarize(rows) != m["summary"]
            or len({r[t]["group"] for r in rows for t in ("local", "public")}) != 256):
        raise ValueError("The training cohorts have changed")
    for i, r in enumerate(rows):
        for t in ("public", "local"):
            v = r[t]
            if not (0 <= v["consecutive"] <= v["matches"] <= v["length"] <= 7 and
                    v["length"] >= 1 and v["first"] == int(v["consecutive"] > 0)):
                raise ValueError("Invalid match counts")
            yield dict(pair=i+1, pool=t, length=v["length"], consecutive=v["consecutive"],
                       matches=v["matches"])


def transfer(folder):
    m = read(folder/"study.json")
    rows = read_rows(folder/"paths.jsonl", m["trajectories"])
    entries = read(PANEL)["rows"]
    names = [key for key, _ in additional([(entries[i*3+j]["id"], None) for j in range(3) for i in range(10)])]
    if (sha_file(PANEL) != PANEL_SHA or m["target"] != TARGET or m["panel"] != PANEL_SHA
            or m["responses"] != PASS_SHA or m["cap"] != 128 or [r["prompt"] for r in rows] != names):
        raise ValueError("Different development trajectories")
    totals = {model: dict.fromkeys(arms, 0) for model, arms in m["rounds"].items()}
    for row in rows:
        n = row["anchors"]
        if not 1 <= n <= 127 or set(row["methods"]) != {"dspark", "dflash-deepspec"}:
            raise ValueError("Unexpected setup")
        for model, arms in row["methods"].items():
            if arms.keys() != totals[model].keys():
                raise ValueError("Missing control")
            for key, data in arms.items():
                width = {"trained-7": 7, "stair-11": 11}.get(key, 15)
                work = data["progress"]
                if len(work) != n or not all(1 <= x <= min(width+1, n-i) for i, x in enumerate(work)):
                    raise ValueError("Invalid verifier progress")
                path = visits(work)
                full = sum(work[i] == width+1 for i in path)
                if len(path) != data["rounds"] or full != data["full"] or not 0 <= data["unchanged"] <= n:
                    raise ValueError("Inconsistent trajectory")
                totals[model][key] += len(path)
                yield dict(prompt=row["prompt"], anchors=n, model=model, variant=key,
                           rounds=len(path), full_blocks=full, same_first_seven=data["unchanged"])
    if totals != m["rounds"]:
        raise ValueError("Different totals")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", choices=["alignment", "transfer"])
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    records = list((transfer if args.study == "transfer" else alignment)(args.folder))
    w = csv.DictWriter(sys.stdout, fieldnames=list(records[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(records)
