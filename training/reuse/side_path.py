"""Replay a fresh chain alongside one path saved from the preceding round.

Both proposals are fixed before verification. A tree following the correct
prefix advances as far as the longer of the two matches, plus one Qwen token
when the answer continues. This file never uses labels to decide when to fork.
"""

import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path

from .length_routes import checked, read_paths, table, walk

SOURCE = "0a10251f156a7e8433b0dafc4a91422bea0b8e801dcaa54af569a82299d11ddc"
ACTIONS = ("copy", "repair", "votes")


def extract(path):
    """Retain advances for the unused draft positions. Omit all token IDs."""
    for p, line in enumerate(checked(path, SOURCE).splitlines(), 1):
        for index, event in enumerate(json.loads(line)["events"]):
            yield dict(
                prompt=p, start=index, fresh=event["fresh"], **{k: event.get(k, 0) for k in ACTIONS}
            )


def validate(steps):
    if not steps:
        raise ValueError("Expected a nonempty answer")
    for i, e in enumerate(steps):
        n = e["fresh"]
        if type(n) is not int or not 1 <= n <= min(8, len(steps) - i):
            raise ValueError("Invalid fresh-chain advance")
        # A disagreement at slot n leaves slots n+1 through 7. The next
        # round can also add one correction or bonus if space remains.
        left = 7 - n
        room = len(steps) - i - n
        for k in ACTIONS:
            x = e[k]
            if type(x) is not int or not (1 <= x <= min(left + 1, room) if left > 0 and room else x == 0):
                raise ValueError("Invalid side-path advance")


def replay(steps, method):
    """A longer side-path match invalidates the fresh proposal's next suffix."""
    if method not in ACTIONS:
        raise ValueError(method)
    validate(steps)
    fresh = [e["fresh"] for e in steps]
    original = list(walk(fresh))
    eligible = [i for i in original if steps[i][method]]
    i = carried = rounds = forks = wins = gain = 0
    while i < len(steps):
        e = steps[i]
        rounds += 1
        forks += int(carried > 0)
        if carried > e["fresh"]:
            wins += 1
            gain += carried - e["fresh"]
            i += carried
            carried = 0
        else:
            i += e["fresh"]
            carried = e[method]
    return dict(
        method=method,
        starts=len(steps),
        fresh=len(original),
        eligible=len(eligible),
        better_on_original=sum(steps[j][method] > fresh[j + fresh[j]] for j in eligible),
        paired=rounds,
        forks=forks,
        wins=wins,
        extra_progress=gain,
    )


def results(root):
    series = {}
    data = (root / "side-paths-14370841.csv").read_bytes()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("Changed side paths")
    for row in csv.DictReader(io.StringIO(data.decode())):
        p, i = int(row["prompt"]), int(row["start"])
        seq = series.setdefault(p, [])
        if len(seq) != i:
            raise ValueError("Starting positions must be consecutive")
        seq.append({k: int(row[k]) for k in ("fresh", *ACTIONS)})
    controls = {p: a for p, a, _ in read_paths(root / "advances-14370998.csv")}
    if controls != {p: [e["fresh"] for e in seq] for p, seq in series.items()}:
        raise ValueError("Fresh advances differ from the independent chain replay")
    for method in ACTIONS:
        for p, seq in series.items():
            yield dict(prompt=p, **replay(seq, method))


DIGEST = "657169301fa8c3906ee8e68a7f6722413199540cee09b15f2132d8b3a571f1a2"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--export", type=Path, help="Path to paths.jsonl from job 14370841")
    args = parser.parse_args()
    print(table(extract(args.export) if args.export else results(args.root)), end="")
