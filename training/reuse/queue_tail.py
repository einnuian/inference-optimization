"""Isolate the work after a full queue first has spare verification rows."""
from __future__ import annotations

import math


def segment(record, slots):
    """Use validated queue traces. A cut counts completed verification calls."""
    ctx = record["details"]
    starts = [s[1] for s in ctx["starts"]]
    paths = ctx["steps"]
    ends = [s+len(p) for s, p in zip(starts, paths, strict=True)]
    if slots not in (2, 4) or len(starts) < slots or len(record["ids"]) != len(paths):
        raise ValueError("Invalid queue geometry")
    # With a ready queue, refill is immediate. Once the last request has been
    # admitted, occupancy only decreases. The first underfull call follows
    # the completion of the (N - slots + 1)th request.
    cut = sorted(ends)[-slots]
    if max(starts) > cut:
        raise ValueError("Unexpected delayed admission")
    result = dict(cut=cut, calls=max(ends)-cut, rows=0, tokens=0, seconds="",
                  status="eligible")
    prefixes = []
    for a, steps in zip(starts, paths, strict=True):
        split = min(cut-a, len(steps))
        prefixes.append(steps[:split])
        result["rows"] += sum(1+s[0] for s in steps[split:])
        result["tokens"] += sum(s[2] for s in steps[split:])
    if not result["calls"]:
        result["status"] = "joint_finish"
    elif max(starts) == cut:
        result["status"] = "prompt_at_boundary"
    elif "finishes" in record:
        times = record["finishes"]
        if (record["endpoint"] != "host_tokens" or len(times) != len(ends)
                or any(not math.isfinite(t) or not 0 < t <= record["seconds"] for t in times)):
            raise ValueError("Use the recorded host completion times for this queue")
        # A callback may occur before the other request's update in the same
        # pass. Report host intervals, never isolated device kernel timings.
        before = max(t for t, e in zip(times, ends) if e <= cut)
        after = [t for t, e in zip(times, ends) if e > cut]
        if min(after) <= before:
            result["status"] = "unresolved_clock"
        else:
            result["seconds"] = max(after)-before
    return result, prefixes


def compare(base, wide, slots):
    """Require a common prefix, assignment and output before attributing a time saving."""
    a, prefix = segment(base, slots)
    b, other = segment(wide, slots)
    status = next((r["status"] for r in (a, b) if r["status"] != "eligible"), "eligible")
    if (a["cut"] != b["cut"] or base["details"]["starts"] != wide["details"]["starts"]
            or prefix != other):
        status = "changed_prefix"
    elif base["ids"] != wide["ids"] or a["tokens"] != b["tokens"]:
        status = "changed_output"
    if ("finishes" in base) != ("finishes" in wide):
        raise ValueError("Missing paired host timing")
    out = dict(status=status)
    for key, d in (("fixed", a), ("expanded", b)):
        out.update({key+"_"+k: v for k, v in d.items() if k != "status"})
    paired = status == "eligible"
    timed = paired and "finishes" in base
    out["break_even_ratio"] = a["calls"]/b["calls"] if paired else ""
    out["mean_step_ratio"] = (b["seconds"]/b["calls"])/(a["seconds"]/a["calls"]) if timed else ""
    out["interval_saving"] = 1-b["seconds"]/a["seconds"] if timed else ""
    return out


def tail_rows(records, slots):
    first, second = {2: ("refill/clipped", "refill/expand"),
                     4: ("slots/four15", "slots/four_expand")}[slots]
    for (rep, direction), baseline in records[first].items():
        wide = records[second][rep, direction]
        yield dict(repeat=rep, direction=direction, reference=first, method=second,
                   **compare(baseline, wide, slots))
