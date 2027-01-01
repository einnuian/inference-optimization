"""Score mirrored queues by prompt identity and charge each wave once."""
from __future__ import annotations

from itertools import combinations
import math

from .artifacts import digest
from .golem_joint import NATIVE
from .golem_queue import COUNT, methods as layouts
from .golem_study import SERIAL
from .packet_cost import LABELS, reference
from .packet_records import duration


def _index(data, records, grader):
    """Keep timing rows in submission order while matching responses by prompt."""
    methods = [*layouts(data), *NATIVE]
    if (data["methods"] != list(layouts(data)) or data["native"] != NATIVE or data["slots"] != 4
            or data["count"] != COUNT or len(data["inputs"]) != COUNT):
        raise ValueError("Expected the registered four-slot queue panel")
    rows, answers = {}, {}
    for row in records:
        method, phase = row["method"], row["phase"]
        if (method not in methods or type(phase) is not int or phase not in (0, 1)
                or (method, phase) in rows or not duration(row["seconds"])):
            raise ValueError("Unexpected queue method, phase or time")
        order = list(range(COUNT))[::-1] if phase else list(range(COUNT))
        if (row["indices"] != order or any(type(i) is not int for i in row["indices"])
                or row["inputs"] != digest([data["inputs"][i] for i in order])):
            raise ValueError("Changed queue order or prompts")
        rows[method, phase] = row
        for i, ids in zip(order, row["ids"], strict=True):
            mark = grader(i, ids)
            if mark not in LABELS:
                raise ValueError("Unsupported answer grade")
            answers[method, phase, i] = ids, mark
    if len(rows) != 2*len(methods):
        raise ValueError("Incomplete queue experiment")
    return rows, answers


def _work(sample, method, slots):
    """Only the controlled scheduler records which requests share a verifier call."""
    calls = utilization = tail = None
    time_utilization = wait = first = ready = p95 = None
    if method in NATIVE:
        usage = [u for row in sample for u in row["usage"]]
        # Ordinary SGLang exposes speculative counters only.
        steps = None if method == "sglang/target" else sum(u["rounds"] for u in usage)
        proposed = sum(u["proposed"] for u in usage)
        accepted = sum(u["accepted"] for u in usage)
    else:
        done = sorted(t for row in sample for t in row["done"])
        n = len(done)
        wait = math.fsum(t for row in sample for _, t in row["admitted"])/n
        first = math.fsum(t for row in sample for t in row["first"])/n
        ready = math.fsum(done)/n
        p95 = done[math.ceil(.95*n)-1]
        rounds = [r for row in sample for r in row["rounds"]]
        live = [r[0] for r in rounds]
        calls = len(live)
        events = [s for row in sample for path in row["steps"] for s in path]
        steps = len(events)
        if steps != sum(live):
            raise ValueError("Request steps disagree with recorded slot occupancy")
        if calls:
            utilization = steps/(slots*calls)
            tail = sum(k < slots for k in live)/calls
            elapsed = math.fsum(b-a for _, _, a, b in rounds)
            active = math.fsum(k*(b-a) for k, _, a, b in rounds)
            time_utilization = active/(slots*elapsed)
        proposed = sum(s[0] for s in events)
        accepted = sum(s[1] for s in events)
    return dict(calls=calls, slot_utilization=utilization, slot_time_utilization=time_utilization,
                tail_fraction=tail, mean_wait_s=wait, mean_first_s=first, mean_ready_s=ready, p95_ready_s=p95,
                request_steps=steps, proposed=proposed, accepted=accepted,
                accepted_per_step=accepted/steps if steps else None,
                acceptance_rate=accepted/proposed if proposed else None)


def _total(rows, answers, method, phases, slots):
    sample = [rows[method, p] for p in phases]
    keys = [(p, i) for p in phases for i in range(COUNT)]
    n = len(keys)
    target = reference(method, SERIAL)
    seconds = math.fsum(r["seconds"] for r in sample)
    tokens = sum(len(answers[method, p, i][0]) for p, i in keys)
    marks = [answers[method, p, i][1] for p, i in keys]
    correct = marks.count("correct")

    def compare(ref):
        equal = lost = gained = 0
        for p, i in keys:
            ids, grade = answers[method, p, i]
            expected, gold = answers[ref, p, i]
            equal += ids == expected
            lost += grade != "correct" and gold == "correct"
            gained += grade == "correct" and gold != "correct"
        return equal, lost, gained

    equal, lost, gained = compare(target)
    controlled, lost_controlled, gained_controlled = compare(SERIAL)
    repeated = sum(answers[method, p, i][0] == answers[method, 1-p, i][0] for p, i in keys)
    return dict(method=method, phase=phases[0] if len(phases) == 1 else "pooled",
                concurrency=slots, prompts=COUNT, requests=n, waves=len(sample),
                seconds=seconds, tokens=tokens, tokens_s=tokens/seconds, gpu_s_1000=1000*seconds/tokens,
                correct=correct, accuracy=correct/n, capped=marks.count("capped"),
                gpu_s_correct=seconds/correct if correct else None,
                target=target, equal_target=equal, mismatch_target=n-equal, lost=lost, gained=gained,
                equal_controlled=controlled, mismatch_controlled=n-controlled,
                lost_controlled=lost_controlled, gained_controlled=gained_controlled,
                equal_repeat=repeated, mismatch_repeat=n-repeated,
                **_work(sample, method, slots))


def _compare(totals, answers, phases, before, after):
    left, right = totals[before], totals[after]
    mismatches = sum(answers[before, p, i][0] != answers[after, p, i][0]
                     for p in phases for i in range(COUNT))
    references = {before, after, left["target"], right["target"], SERIAL}
    exact_refs = all(totals[m]["equal_target"] == totals[m]["equal_repeat"] ==
                     totals[m]["equal_controlled"] == left["requests"] for m in references)
    a, b = left["seconds"], right["seconds"]
    cost = None
    if left["correct"] and right["correct"]:
        cost = 100*(1-right["gpu_s_correct"]/left["gpu_s_correct"])
    return dict(before=before, after=after, phase=left["phase"], prompts=COUNT, requests=left["requests"],
                mismatches=mismatches, identical=mismatches == 0, exact_references=exact_refs,
                exact=mismatches == 0 and exact_refs, elapsed_ratio=a/b,
                saved_pct=100*(1-b/a), correct_cost_saved_pct=cost)


def summarize(data, records, grader):
    """Describe each submission order and pool the two runs on the same prompts."""
    rows, answers = _index(data, records, grader)
    totals, comparisons = [], []
    for phases in ((0,), (1,), (0, 1)):
        table = {m: _total(rows, answers, m, phases, data["slots"]) for m in [*layouts(data), *NATIVE]}
        totals.extend(table.values())
        arms = [m for m in layouts(data) if m != SERIAL]
        for before, after in combinations([SERIAL, *NATIVE, *arms], 2):
            comparisons.append(_compare(table, answers, phases, before, after))
    return dict(totals=totals, comparisons=comparisons)
