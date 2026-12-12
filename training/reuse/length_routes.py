"""Separate the effect of extra guesses from changes in the first seven predictions.

Only deidentified integer advances enter the export. A switch after seeing the
rest of an answer is a bound on a simulation, never a measured decoding policy.
"""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path

DEPTHS = (7, 11, 15)
TABLES = {
    "depth-14373438.csv": "c3b3bc24361d6fe26beee8862529384b0e8400ab93e5e2ffcbf62f6324ec1a3a",
    "depth-14373439.csv": "4cc2b868babd8d04352d1084716bbbb1993de7c9226ff77534dadc7c121b223b",
}
SOURCE = "f405029828649704268e4baa97b7d9adecd8013fbd268cda3acdbcae0726ed41"


def checked(path, h):
    data = path.read_bytes()
    if sha256(data).hexdigest() != h:
        raise ValueError("Changed fixed-answer source")
    return data.decode("utf8")


def core_agreement(root):
    """core_equal compares depths. dense_matches compares two heads at one depth."""
    rows = {}
    for filename, checksum in TABLES.items():
        records = csv.DictReader(io.StringIO(checked(root / filename, checksum)))
        for r in records:
            if r["proposal"] != "recursive" or r["method"] != "chain":
                continue
            p, d = int(r["prompt"]), int(r["depth"])
            n, e, h = [int(r[k]) for k in ("starts", "core_equal", "dense_matches")]
            if (
                (p, d) in rows
                or d not in DEPTHS
                or not 0 < n <= 127
                or not 0 <= e <= n
                or h != n
                or d == 7
                and e != n
            ):
                raise ValueError("Invalid depth comparison")
            rows[p, d] = (n, e, h, int(r["rounds"]))
    if set(rows) != {(p, d) for p in range(1, 31) for d in DEPTHS} or any(
        rows[p, d][0] != rows[p, 7][0] for p, d in rows
    ):
        raise ValueError("Missing or unmatched depth controls")
    for first, last in ((1, 10), (11, 30), (1, 30)):
        for d in DEPTHS:
            cells = [rows[p, d] for p in range(first, last + 1)]
            n, e, h, checks = map(sum, zip(*cells))
            yield dict(
                first=first,
                last=last,
                depth=d,
                starts=n,
                core_equal=e,
                core_changes=n - e,
                prompts_changed=sum(a != b for a, b, _, _ in cells),
                dense_matches=h,
                checks=checks,
            )


def advance_export(folder):
    """Anonymize the ten original CPU trajectories in job 14370998."""
    info = json.loads(checked(folder / "study.json", SOURCE))
    data = checked(folder / "paths.jsonl", info["trajectories"])
    for p, line in enumerate(data.splitlines(), 1):
        r = json.loads(line)
        a, b, c = (r["progress"][k] for k in ("trained-7", "stair-11", "stair-15"))
        if not (len(a) == len(b) == len(c) == r["anchors"] and b == [min(12, x) for x in c]):
            raise ValueError("Earlier eleven guesses must be a truncation of fifteen")
        for i in range(len(a)):
            yield dict(prompt=p, start=i, original7=a[i], extended15=c[i])


def table(rows):
    out = io.StringIO()
    rows = list(rows)
    w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


ADVANCES = "61f8e7b816f531b3aad78477a8d6a12353a907d18411427aeac8a0379e2855df"


def read_paths(path):
    series = {}
    for r in csv.DictReader(io.StringIO(checked(path, ADVANCES))):
        p, i = int(r["prompt"]), int(r["start"])
        base, extension = series.setdefault(p, ([], []))
        if i != len(base):
            raise ValueError("Changed starting position")
        base.append(int(r["original7"]))
        extension.append(int(r["extended15"]))
    if set(series) != set(range(1, 11)):
        raise ValueError("Use all ten original answers")
    for p, (a, c) in series.items():
        yield p, a, c


def routes(a, c):
    """Every entry includes a correction or bonus, unless the answer ends first."""
    if not a or len(a) != len(c):
        raise ValueError("Unpaired routes")
    for d, v in ((7, a), (15, c)):
        if any(type(x) is not int or not 1 <= x <= min(d + 1, len(c) - j) for j, x in enumerate(v)):
            raise ValueError("Invalid number of committed tokens")
    return {d: [min(x, d + 1) for x in c] for d in DEPTHS}


def walk(v):
    i = 0
    while i < len(v):
        yield i
        step = v[i]
        if not 1 <= step <= len(v) - i:
            raise ValueError("Invalid step")
        i += step


def isolate(p, a, c):
    widths = routes(a, c)
    first = list(walk(a))
    changed = {j for j, t in enumerate(a) if widths[7][j] != t}
    checks = [len(list(walk(widths[d]))) for d in DEPTHS]
    return dict(
        prompt=p,
        starts=len(a),
        advance_changes=len(changed),
        visited_changes=len(changed.intersection(first)),
        original7=len(first),
        same_scores7=checks[0],
        same_scores11=checks[1],
        same_scores15=checks[2],
        saved_by_change=len(first) - checks[0],
        saved_by_length=checks[0] - checks[2],
    )


def schedule(widths, extra):
    """Costs are in hundredths of a seven-position round. The draft work is hypothetical."""
    n = len(widths[7])
    if type(extra) is not int or extra < 0:
        raise ValueError("Expected a nonnegative overhead in percentage points")
    cost = {d: 100 + extra * j for j, d in enumerate(DEPTHS)}
    fixed = [len(list(walk(widths[d]))) * cost[d] for d in DEPTHS]
    oracle = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        oracle[i] = min(cost[d] + oracle[i + widths[d][i]] for d in DEPTHS)
    # Use only the preceding advance. This rule is exploratory.
    i, d, delayed = 0, 11, 0
    while i < n:
        advance = widths[d][i]
        delayed += cost[d]
        i += advance
        d = 15 if advance >= 8 else 7 if advance <= 3 else 11
    return dict(
        fixed7=fixed[0],
        fixed11=fixed[1],
        fixed15=fixed[2],
        per_answer=min(fixed),
        per_round=oracle[0],
        previous_advance=delayed,
    )


def summary(paths):
    paths = list(paths)
    for extra in (0, 1, 2, 3, 4, 5, 6, 8, 10):
        results = [schedule(routes(a, c), extra) for _, a, c in paths]
        totals = {k: sum(r[k] for r in results) for k in results[0]}
        first = min(totals[k] for k in ("fixed7", "fixed11", "fixed15"))
        yield dict(
            extra_pct=extra,
            **totals,
            best_fixed=first,
            oracle_saving_pct=round(100 * (1 - totals["per_round"] / first), 6),
            previous_saving_pct=round(100 * (1 - totals["previous_advance"] / first), 6),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--export", type=Path, help="Original directory of job 14370998")
    parser.add_argument("--view", choices=("core", "length", "switch"), default="core")
    args = parser.parse_args()
    if args.export:
        rows = advance_export(args.export)
    elif args.view == "core":
        rows = core_agreement(args.root)
    else:
        paths = read_paths(args.root / "advances-14370998.csv")
        rows = (isolate(*r) for r in paths) if args.view == "length" else summary(paths)
    print(table(rows), end="")
