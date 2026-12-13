"""Time the two host-visible answers separately from the original throughput run."""
from __future__ import annotations

from .artifacts import digest
from .native_panel import validate_ids


def observe_first(key):
    rep, group, _, method = key
    return bool((rep+group+int(digest(method)[:8], 16)) % 2)


def trace(key, runner):
    """Collect equal numbers of instrumented and uninstrumented decodes, in both orders."""
    ready = [None, None]

    def mark(i, seconds):
        if type(i) is not int or i not in (0, 1) or ready[i] is not None:
            raise ValueError("Duplicate or invalid owner at completion")
        ready[i] = seconds

    observed = observe_first(key)
    if observed:
        clocks, baseline = runner(mark), runner(None)
    else:
        baseline, clocks = runner(None), runner(mark)
    elapsed, ids, details = clocks
    return baseline, dict(first=observed, seconds=elapsed, ready=ready, ids=ids, details=details)


def order(method, details):
    if method.startswith("successive/"):
        return [0, 1]
    return sorted((0, 1), key=lambda i: (details["stats"]["lengths"][i], i))


def endpoints(row, data, validate):
    """A synchronous batch exposes both answers on return. It has no separate stop clock."""
    method = row["method"]
    name = method.split("/")[0]
    batch = name in ("transformers", "sglang")
    if not data.get("latency"):
        if "observed" in row:
            raise ValueError("Unexpected observation in a pair-only record")
        return {}
    if batch:
        if "observed" in row:
            raise ValueError("Synchronous batch APIs expose only the return time")
        return dict(endpoint="batch_return", latency_a=row["seconds"], latency_b=row["seconds"],
                    observed_seconds="", observed_first="", observed_exact="", observed_same_trace="")
    recorded = row["observed"]
    key = row["repeat"], row["group"], row["order"], method
    elapsed = recorded["seconds"]
    ready = recorded["ready"]
    if (recorded["first"] is not observe_first(key) or len(ready) != 2
            or type(elapsed) not in (int, float) or not 0 < elapsed < float("inf")
            or any(type(x) not in (int, float) or not 0 < x <= elapsed for x in ready)
            or len(recorded["ids"]) != 2):
        raise ValueError("Invalid observation order, ready times or group duration")
    for ids in recorded["ids"]:
        validate_ids(ids, data["cap"], data["eos"])
    validate(dict(method=method, ids=recorded["ids"], details=recorded["details"]), data)
    a, b = order(method, recorded["details"])
    if ready[a] > ready[b]:
        raise ValueError("Completion sequence conflicts with the recorded request advances")
    return dict(endpoint="single_return" if name == "successive" else "host_tokens",
                latency_a=ready[0], latency_b=ready[1], observed_seconds=elapsed,
                observed_first=recorded["first"], observed_exact=recorded["ids"] == row["ids"],
                observed_same_trace=recorded["details"] == row["details"])


def aggregate(rows):
    """Keep the elapsed time for the pair distinct from each time to an answer."""
    if not rows:
        raise ValueError("Missing observed groups")
    kind = {r["endpoint"] for r in rows}
    if len(kind) != 1:
        raise ValueError("Mixing incompatible latency definitions")
    ends = [[r["latency_a"], r["latency_b"]] for r in rows]
    n = len(ends)
    metrics = dict(endpoint=rows[0]["endpoint"], mean_latency_s=sum(map(sum, ends))/(2*n),
                   mean_first_ready_s=sum(map(min, ends))/n, mean_both_ready_s=sum(map(max, ends))/n)
    matched = [r for r in rows if r["observed_exact"] and r["observed_same_trace"]]
    a = sum(r["observed_seconds"] for r in matched)
    b = sum(r["seconds"] for r in matched)
    paired = metrics["endpoint"] != "batch_return"
    metrics.update(tracked_same_groups=len(matched) if paired else "",
                   tracked_time_ratio=a/b if paired and len(matched) == n else "")
    return metrics
