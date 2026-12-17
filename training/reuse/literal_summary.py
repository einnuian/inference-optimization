"""Validate and compare the individual Compact history votes from job 14393674."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from ..candidate_retention import sha_file
from .literal_attention import MODES
from .paired import export

SHA256 = "2edd376b6a3e92b7c188fb2bb695de80eb7bf93fb9fdfaa2074e2c95db2a4a17"
METHODS = ("original", *MODES)
METRICS = ("chain", "tree15", "tree31")


def unpack(records):
    """Keep a conversation and all five interventions together in every draw."""
    n = len(METHODS)
    if len(records) != 256*n:
        raise ValueError("Expected five results for each of 256 conversations")
    for i in range(256):
        block = records[i*n:(i+1)*n]
        length = int(block[0]["length"])
        if not 1 <= length <= 7:
            raise ValueError("Invalid target length")
        for row, method in zip(block, METHODS, strict=True):
            if (int(row["window"]) != i+1 or row["method"] != method or int(row["length"]) != length
                    or not 0 <= float(row["mass"]) <= 1.000001 or int(row["unique_best"]) not in (0, 1)
                    or (float(row["mass"]) == 0 and int(row["unique_best"]))
                    or (method == "original" and float(row["mass"]) != 0)
                    or not 0 <= int(row["tree15"]) <= int(row["tree31"]) <= length
                    or not 0 <= int(row["chain"]) <= length or not 0 <= int(row["base"]) <= length):
                raise ValueError("Changed window, mode, vote or prefix length")
    cells = {(m, k): np.array([int(r[k]) for r in records[j::n]])
             for j, m in enumerate(METHODS) for k in METRICS}
    if [int(cells["original", k].sum()) for k in METRICS] != [192, 326, 355]:
        raise ValueError("Unmodified predictions differ from job 14392564")
    return cells


def compare(records):
    cells = unpack(records)
    draws = np.random.default_rng(20261213).multinomial(256, [1/256]*256, size=10000)
    result = []
    for m in MODES:
        controls = ["original"]
        if m.startswith("learned"):
            controls.append(m.replace("learned", "uniform"))
        for ctrl in controls:
            for k in METRICS:
                x, y = cells[m, k], cells[ctrl, k]
                z = x-y
                lo, hi = np.percentile((draws@z)/len(z), [2.5, 97.5])
                result.append(dict(method=m, reference=ctrl, metric=k, groups=len(z),
                                   total=int(x.sum()), control=int(y.sum()), difference=z.mean(),
                                   low=lo, high=hi, improved=int((z > 0).sum()), worse=int((z < 0).sum())))
    return result


def load(path):
    if sha_file(path) != SHA256:
        raise ValueError("Use the published vote records from job 14393674")
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("records", type=Path)
    print(export(compare(load(parser.parse_args().records))), end="")
