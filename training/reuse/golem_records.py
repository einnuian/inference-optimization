"""Reconcile timed Golem advances with a full tree replay at each concurrency."""
from __future__ import annotations

from . import packet_records
from .artifacts import digest
from .native_panel import validate_ids


def _audited(data, audits, truth, traces):
    """Check the audit schedule before regrouping each load for independent replay."""
    expected = (key for key in packet_records.sequence(data["labels"], data["methods"]) if key[0] == 0)
    records = {}
    for row, (_, _, group, name) in zip(audits, expected, strict=True):
        if (row.get("method") != name or row.get("indices") != group
                or any(type(i) is not int for i in row["indices"])
                or any(not isinstance(row.get(k), list) for k in ("ids", "events"))):
            raise ValueError("The audit order differs from the first timing pass")
        for i, ids, events in zip(group, row["ids"], row["events"], strict=True):
            validate_ids(ids, data["cap"], data["eos"])
            if not isinstance(events, list):
                raise ValueError("Expected a list of audit steps")
            for event in events:
                if (not isinstance(event, list) or len(event) != 7
                        or any(type(x) is not int for x in event[:4])
                        or any(not isinstance(x, list) for x in event[4:])):
                    raise ValueError("Invalid audit step")
            records[name, i, len(group)] = dict(method=name, index=i, ids=ids, events=events)
    for size in (1, 4):
        ordered = [records[m, i, size] for m in data["methods"] for i in range(len(truth))]
        steps = {(m, i): t for (m, i, n), t in traces.items() if n == size}
        packet_records.paths(data, ordered, truth, steps)
    return records


def _measured(rows, name, size):
    """Count joint verifier calls once and proposals for each active request."""
    sample = [r for r in rows if r["method"] == name and len(r["indices"]) == size]
    steps = [s for r in sample for path in r["steps"] for s in path]
    proposed = sum(s[0] for s in steps)
    accepted = sum(s[1] for s in steps)
    return dict(method=name, concurrency=size, requests=size*len(sample),
                calls=sum(r["calls"] for r in sample), request_steps=len(steps),
                proposed=proposed, accepted=accepted, advanced=sum(s[2] for s in steps),
                accepted_per_step=accepted/len(steps) if steps else None,
                acceptance_rate=accepted/proposed if proposed else None)


def verify(data, rows, audits, serial, base, batched, *, fixed_readout=False, interleaved=None, wide=None):
    """Compare both timing passes and count prompts whose trees or advances change."""
    methods = [serial, base, batched]
    layouts = {serial: [1, False], base: [32, True], batched: [32, True]}
    grouped = {batched}
    if wide is not None and interleaved is None:
        raise ValueError("Register the interleaved pair before the wide comparison")
    alternates = [x for x in (interleaved, wide) if x is not None]
    for left, both in alternates:
        if fixed_readout or len({*methods, left, both}) != len(methods)+2:
            raise ValueError("Expected two distinct alternate verifier methods")
        methods.extend((left, both))
        layouts.update({left: [32, True], both: [32, True]})
        grouped.add(both)
    count = len(data["labels"])
    if (data["methods"] != methods or digest(data["layouts"]) != digest(layouts)
            or len(data["inputs"]) != count or data.get("count", count) != count):
        raise ValueError("Expected serial Qwen and two 31-node Golem methods on the same prompts")
    for row in rows:
        if (any(type(row.get(k)) is not int for k in ("repeat", "order"))
                or any(not isinstance(row.get(k), list) for k in ("indices", "steps", "ids", "first", "ready"))
                or any(type(i) is not int for i in row["indices"])
                or any(not isinstance(path, list) for path in row["steps"])):
            raise ValueError("Invalid timing record")
    limits = {m: width-1 for m, (width, _) in layouts.items()}
    truth, traces = packet_records.verify(data, rows, serial, limits, by_load=True)
    records = _audited(data, audits, truth, traces)
    totals = {(m, n): _measured(rows, m, n) for n in (1, 4) for m in methods}

    def proposals(name, i, size):
        return [(e[4], e[6]) for e in records[name, i, size]["events"]]

    def compare(left, a, right, b):
        drafts = sum(proposals(left, i, a) != proposals(right, i, b) for i in range(count))
        advances = sum(traces[left, i, a] != traces[right, i, b] for i in range(count))
        # A fixed head can change both loads. Its own trees must match across loads.
        # Changing verifier grid order must never affect the draft path.
        same_path = (left == right if fixed_readout
                     else (left in grouped and a == 4) == (right in grouped and b == 4))
        if same_path and any(
                records[left, i, a]["events"] != records[right, i, b]["events"] for i in range(count)):
            raise ArithmeticError(f"Golem audit drift between {left} C{a} and {right} C{b}")
        first, second = totals[left, a], totals[right, b]
        return dict(left_method=left, left_concurrency=a, right_method=right, right_concurrency=b,
                    changed_proposals=drafts, changed_advances=advances,
                    calls_delta=second["calls"]-first["calls"],
                    accepted_delta=second["accepted"]-first["accepted"])

    changes = [compare(m, 1, m, 4) for m in methods]
    changes.extend(compare(base, n, batched, n) for n in (1, 4))
    for left, both in alternates:
        for a, b in ((base, left), (batched, both), (left, both)):
            changes.extend(compare(a, n, b, n) for n in (1, 4))
    return dict(measured=list(totals.values()), changes=changes)
