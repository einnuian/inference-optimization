"""Compare uniform widths at each live group size under real verifier limits.

The width includes the anchor. One launch processes all currently live requests.
Only the number of live requests can change the choice. A schedule with fewer
rounds can still require more total rows or a slower graph at the same shape.
"""
from __future__ import annotations

from collections import Counter
import os

from ..candidate_retention import sha_file, write_json
from .paired import export
from .quartet_width import STEP, compile_answer
from .quartet_report import compare
from .route_inputs import CAP, TRAIN, VALID, arguments, compact_tables, math_tables

# The four entries give the widths at one, two, three and four live requests.
SUPPORTED = (8, 16, 32, 48, 64)
SCHEDULES = {
    "fixed8": (8, 8, 8, 8),
    "fixed16": (16, 16, 16, 16),
    "fixed32": (32, 32, 32, 32),
    "total32": (32, 16, 8, 8),
    "total48": (48, 16, 16, 8),
    "total64": (64, 32, 16, 16),
    "total96": (64, 48, 32, 16),
    "total128": (64, 64, 32, 32),
    "last64": (64, 32, 32, 32),
    "last48": (48, 32, 32, 32),
    "last32": (32, 16, 16, 16),
    "pair32": (32, 32, 16, 16),
    "pair48": (48, 48, 32, 32),
}


def measure(group, widths):
    if (len(group) != 4 or len({x.key for x in group}) != 4 or len(widths) != 4
            or any(w not in SUPPORTED or k*w > 128 for k,w in enumerate(widths, 1))):
        raise ValueError("Invalid concurrent tree shape")
    pos, done, histogram = [0]*4, [0]*4, Counter()
    rounds = 0
    while active := [i for i,x in enumerate(group) if pos[i] < len(x.advance)]:
        size = len(active)
        width = widths[size-1]
        histogram[size] += 1
        rounds += 1
        for idx in active:
            n = group[idx].advance[pos[idx]][width//STEP-1]
            if not 1 <= n <= len(group[idx].advance)-pos[idx]:
                raise ValueError("Invalid advance at chosen width")
            pos[idx] += n
            done[idx] = rounds
    total = sum(k*histogram[k] for k in range(1, 5))
    lower = max(x.oracle for x in group)
    if sum(done) != total or rounds != max(done) or rounds < lower:
        raise ValueError("Incorrect completion count")
    return dict(tokens=sum(pos), rounds=rounds, active=total, lower=lower, unequal=0,
                rows=sum(k*histogram[k]*widths[k-1] for k in range(1,5)),
                **{f"live_{k}": histogram[k] for k in range(1,5)},
                **{f"finish_{k}": v for k,v in enumerate(done)})


def screen(items):
    n = len(items)
    start = TRAIN if n == VALID else 0
    if n not in (24, VALID) or sorted(x.key for x in items) != list(range(start,start+n)):
        raise ValueError("Use only the registered development splits")
    order = sorted(items, key=lambda x: x.key)
    answers = [compile_answer(item) for item in order]
    cells = {}
    for key, widths in SCHEDULES.items():
        cells[key] = [dict(group=i//4, **measure(answers[i:i+4], widths)) for i in range(0,n,4)]
    if sum(c["active"] for c in cells["fixed32"]) != sum(item.limits["original"] for item in order):
        raise ValueError("The original route must agree")
    summaries = [dict(schedule=k, reference=ref, **compare(rows,cells[ref]))
                 for ref in ("fixed16","fixed32") for k,rows in cells.items()]
    cases = [dict(schedule=k, **r) for k, rows in cells.items() for r in rows]
    return cases, summaries


def main():
    args = arguments()
    if args.cohort == "math":
        tables, source = math_tables(args)
    else:
        items, source = compact_tables(args)
        tables = {("compact", CAP): items[TRAIN:]}
    detail, stats = [], []
    for (model, cap),items in sorted(tables.items()):
        a, b = screen(items)
        for dest, rows in ((detail, a), (stats, b)):
            dest.extend(dict(model=model, horizon=cap, **r) for r in rows)
        print("MEASURED", model, cap, len(items), flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, rows in (("groups",detail), ("pairs",stats)):
        path = args.out/(name+".csv")
        path.write_text(export(rows))
        files[name] = dict(count=len(rows), sha256=sha_file(path))
    write_json(args.out/"complete.json", dict(release=os.environ["REUSE_COMMIT"],
               job=os.environ["SLURM_JOB_ID"], source=source, files=files, schedules=SCHEDULES))


if __name__ == "__main__":
    main()
