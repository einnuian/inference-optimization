"""Reconstruct the published Compact expansion table without text or token IDs."""
from __future__ import annotations

import csv
from pathlib import Path

from ..candidate_retention import sha_file
from .artifacts import read
from .horizon_probe import ARMS, PARENTS
from .paired import export
from .selection import FEATURES

RECEIPT = "a8eec7592da19c4ea724a2f1ab0628438c773d38c56803eb9e7560b2b88bb403"


def paired(folder):
    path = folder/"complete.json"
    if sha_file(path) != RECEIPT:
        raise ValueError("Expected the original expansion probe")
    doc = read(path)
    if doc["panel"] != FEATURES or set(doc["studies"]) != set(PARENTS):
        raise ValueError("Changed validation panel or models")
    for name in PARENTS:
        p = folder/(name+".csv")
        if sha_file(p) != doc["studies"][name]["sha256"]:
            raise ValueError("Changed expansion file")
        with p.open() as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != len(ARMS)*128:
            raise ValueError("Missing expansion records")
        for i in range(128):
            cohort = rows[4*i:4*i+4]
            if (tuple(x["arm"] for x in cohort) != ARMS or
                    any(int(x["window"]) != i or x["possible"] != cohort[0]["possible"] for x in cohort)):
                raise ValueError("Unpaired windows")
            a, b, c, d = cohort
            yield dict(model=name, window=i, eligible=a["possible"], original_hits=a["hit"],
                       open_hits=b["hit"], open_token_changes=b["changed_tokens"],
                       open_vector_changes=b["changed_positions"], open_max_abs=b["max_change"],
                       nested_hits=c["hit"], nested_token_changes=c["changed_tokens"],
                       nested_vector_changes=c["changed_positions"], perturbed_hits=d["hit"],
                       perturbed_token_changes=d["changed_tokens"],
                       perturbed_vector_changes=d["changed_positions"])


def summary(rows):
    groups = {}
    for x in rows:
        key, j = x["model"], int(x["window"])
        batch = groups.setdefault(key, {})
        n = int(x["eligible"])
        if key not in PARENTS or j in batch or not 1 <= n <= 7:
            raise ValueError("Invalid window")
        for arm in ("original", "open", "nested", "perturbed"):
            if not 0 <= int(x[arm+"_hits"]) <= n:
                raise ValueError("Impossible number of consecutive matches")
        for arm in ("nested", "perturbed"):
            if (int(x[arm+"_hits"]) != int(x["original_hits"])
                    or any(int(x[arm+suffix]) for suffix in ("_token_changes", "_vector_changes"))):
                raise ValueError("A protected vector or prediction changed")
        changes = int(x["open_token_changes"])
        if not 0 <= changes <= 7 or (not changes and int(x["original_hits"]) != int(x["open_hits"])):
            raise ValueError("Invalid change count")
        batch[j] = x
    if set(groups) != set(PARENTS) or any(set(b) != set(range(128)) for b in groups.values()):
        raise ValueError("Missing windows or models")
    for key in PARENTS:
        data = list(groups[key].values())
        yield dict(model=key, full=sum(int(x["eligible"]) == 7 for x in data),
                   hits=sum(int(x["original_hits"]) for x in data),
                   seven=sum(int(x["original_hits"]) == 7 for x in data),
                   tokens=sum(int(x["open_token_changes"]) for x in data),
                   windows=sum(int(x["open_token_changes"]) > 0 for x in data),
                   advances=sum(int(x["open_hits"]) != int(x["original_hits"]) for x in data))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    src = p.parse_args().source
    if src.is_dir():
        print(export(list(paired(src))), end="")
    else:
        with src.open() as f:
            print(export(list(summary(csv.DictReader(f)))), end="")
