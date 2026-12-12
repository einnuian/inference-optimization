"""Cost of picking one DSpark length for a request, after seeing both repeats."""
import csv
from hashlib import sha256
from math import isfinite
from pathlib import Path
import sys

METHODS = ("dspark/graph-7", "dspark/graph-11", "dspark/graph-15", "dspine/graph-15")
# Job 14372201 enumerated the first prompt from each benchmark in panel order.
NAMES = ("mt-bench", "alpaca", "arena-hard-v2", "cnn-dm", "gsm8k", "math500", "aime25",
         "humaneval", "mbpp", "livecodebench")
MATH = {"gsm8k", "math500", "aime25"}
SOURCE = "4e7d08be4fdae9a782e6eafc0273f5ee49162f374e03743cceb86a475be007cd"


def group_times(rows, names=NAMES):
    """Keep prompt pairs intact. The best single length may differ by prompt."""
    data, lengths = {}, {}
    for r in rows:
        if r["method"] not in METHODS:
            continue
        p, repeat = int(r["prompt"]), int(r["repeat"])
        key = p, repeat, r["method"]
        sec, count, rounds = float(r["seconds"]), int(r["output_tokens"]), int(r["verifier_steps"])
        if (key in data or r["job"] != "14372201" or r["serial_same"] != "1"
                or not 1 <= p <= len(names) or repeat not in (0, 1) or not isfinite(sec)
                or sec <= 0 or not 1 <= rounds < count or lengths.setdefault(p, count) != count):
            raise ValueError("Unpaired output, invalid measurement or changed allocation")
        data[key] = sec, rounds
    if len(data) != 2 * len(names) * len(METHODS):
        raise ValueError("Missing timing rows")
    records = []
    for i, name in enumerate(names, 1):
        pairs = [[data[i, rep, m] for rep in (0, 1)] for m in METHODS]
        seconds = [a[0]+b[0] for a, b in pairs]
        checks = [a[1]+b[1] for a, b in pairs]
        win = min(range(3), key=seconds.__getitem__)
        records.append(dict(benchmark=name, tokens=2*lengths[i], checks7=checks[0],
                            checks11=checks[1], checks15=checks[2], spine_checks=checks[3],
                            sec7=seconds[0], sec11=seconds[1], sec15=seconds[2], spine_sec=seconds[3],
                            hindsight_sec=seconds[win], saved_sec=seconds[0]-seconds[1]))
    return records


def summaries(records):
    for key, group in [("math", [r for r in records if r["benchmark"] in MATH]),
                       ("other", [r for r in records if r["benchmark"] not in MATH]),
                       ("all", records)]:
        if not group:
            raise ValueError("Incomplete benchmark groups")
        yield dict(benchmark=key, **{k: sum(r[k] for r in group) for k in group[0] if k != "benchmark"})


if __name__ == "__main__":
    f = Path(sys.argv[1])/"a6000-14372201.csv"
    if sha256(f.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("The published timing panel changed")
    with f.open() as stream:
        report = group_times(csv.DictReader(stream))
    out = csv.DictWriter(sys.stdout, report[0].keys(), lineterminator="\n")
    out.writeheader()
    out.writerows(report)
    out.writerows(summaries(report))
