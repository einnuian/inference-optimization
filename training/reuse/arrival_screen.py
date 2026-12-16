"""Replay exact first-come, first-served refill on the frozen development answers."""
from __future__ import annotations

from collections import Counter
import os

from ..candidate_retention import sha_file, write_json
from .hardware_width import SCHEDULES, SUPPORTED, measure
from .paired import export
from .quartet_width import STEP, compile_answer
from .route_inputs import COMPLETE, arguments, math_tables


def drain(queue, widths):
    """All requests arrive together. A free owner takes the next request immediately."""
    if (len(queue) not in (4, 8, 12, 24) or len(set(a.key for a in queue)) != len(queue)
            or len(widths) != 4 or any(k not in SUPPORTED or i*k > 128 for i,k in enumerate(widths,1))):
        raise ValueError("Unexpected request group or verifier shape")
    issued = finished = elapsed = 0
    active = {}
    histogram = Counter()
    start, ends = {}, {}
    while finished < len(queue):
        for owner in range(4):
            while owner not in active and issued < len(queue):
                idx = issued
                issued += 1
                start[idx] = elapsed
                if queue[idx].advance:
                    active[owner] = idx, 0
                else:
                    ends[idx] = elapsed
                    finished += 1
        n = len(active)
        if not n:
            break
        if n < 4 and issued != len(queue):
            raise ValueError("Queue did not fill a free owner")
        elapsed += 1
        histogram[n] += 1
        w = widths[n-1]
        for owner in sorted(active):
            i, cursor = active[owner]
            work = queue[i].advance
            step = work[cursor][w//STEP-1]
            if not 1 <= step <= len(work)-cursor:
                raise ValueError("Out-of-range verified prefix")
            if cursor+step == len(work):
                del active[owner]
                finished += 1
                ends[i] = elapsed
            else:
                active[owner] = i, cursor+step
    count = sum(n*r for n,r in histogram.items())
    if (finished!=len(queue) or max(ends.values())!=elapsed or count!=sum(ends.values())-sum(start.values())
            or list(start.values())!=sorted(start.values())):
        raise ValueError("Changed arrival order or unmatched decisions")
    stats = dict(rounds=elapsed, active=count, wait=sum(start.values()), completion=sum(ends.values()),
                 rows=sum(widths[n-1]*n*r for n,r in histogram.items()),
                 **{f"live_{k}": histogram[k] for k in range(1,5)})
    if len(queue) == 4:
        closed = measure(queue, widths)
        if any(stats[k] != closed[k] for k in ("rounds","active","rows","live_1","live_2","live_3","live_4")):
            raise ValueError("Four arrivals must reproduce the closed quartet")
    return stats


def replays(items):
    if len(items)!=24 or sorted(a.key for a in items)!=list(range(24)):
        raise ValueError("Use the registered 24 math answers")
    ordered = [compile_answer(x) for x in sorted(items, key=lambda a:a.key)]
    # Preserve the primary order. Rotations and reversals test last-response sensitivity.
    for reverse in (False, True):
        sequence = ordered[::-1] if reverse else ordered
        for first in range(0,24,4):
            line = sequence[first:]+sequence[:first]
            for size in (4,8,12,24):
                fixed = None
                for name, widths in SCHEDULES.items():
                    c = Counter()
                    for k in range(0,24,size):
                        c.update(drain(line[k:k+size], widths))
                    if name=="fixed32":
                        fixed = c
                        if c["active"] != sum(x.limits["original"] for x in items):
                            raise ValueError("The fixed policy must preserve calls under refill")
                    if name in ("last48","last64"):
                        if fixed is None or any(c[x]!=fixed[x] for x in ("wait","live_2","live_3","live_4")):
                            raise ValueError("A solo change cannot alter earlier work")
                    yield dict(reverse=int(reverse), first=first, arrivals=size, schedule=name, **c)


def main():
    args = arguments()
    if args.cohort != "math":
        raise ValueError("Use only development math trajectories")
    tables, source = math_tables(args)
    records = []
    for model in ("spine","compact"):
        records.extend(dict(model=model, **r) for r in replays(tables[model,COMPLETE]))
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out/"admission.csv"
    path.write_text(export(records))
    write_json(args.out/"complete.json", dict(release=os.environ["REUSE_COMMIT"],
               job=os.environ["SLURM_JOB_ID"], source=source, schedules=SCHEDULES,
               files={"admission": dict(count=len(records),sha256=sha_file(path))}))
    print("ADMISSION", len(records), flush=True)


if __name__ == "__main__":
    main()
