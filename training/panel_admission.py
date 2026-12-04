"""Estimate uninterrupted panel wall time from immutable completed law measurements on this filesystem."""
import math
from .candidate_retention import sha_file,write_json
from .select_reserve_checkpoint import read


def law_cost(folder, evidence):
    marker=folder/"attempt-identity.json"
    summary=folder/"summary.json"
    complete=read(folder/"completed-law.json")
    run=read(folder/"run.json")
    result=read(summary)
    if (complete["status"]!="passed" or complete["evidence"]!=evidence or complete["identity"]!=read(marker)["identity"]
            or evidence["summary_sha256"]!=sha_file(summary) or result["run_sha256"]!=sha_file(folder/"run.json")
            or result["cycles_sha256"]!=evidence["cycles_sha256"] or sha_file(folder/"cycles.jsonl")!=evidence["cycles_sha256"]
            or run["job_id"]!=read(marker)["job_id"] or run["gpu_uuid"]!=evidence["gpu_uuid"]):
        raise ValueError("Panel admission requires the completed law's original attempt, GPU and raw evidence")
    labels = run["candidate_order"]
    repeats, turns, warmups = (run[k] for k in ("repetitions","requested_turns","warmup_turns_per_candidate_repeat"))
    if (not labels or set(labels) != set(result["candidates"]) or len(set(labels)) != len(labels)
            or any(type(n) is not int or n < 1 for n in (repeats, turns))
            or type(warmups) is not int or warmups < 0
            or evidence["run_sha256"] != result["run_sha256"] or evidence["job_id"] != run["job_id"]):
        raise ValueError("Verified panel timing requires its registered candidates, rotation count and allocation")
    costs=[]
    for label in labels:
        item=result["candidates"][label]
        duration=item["total_including_prefill_seconds"]
        if (item["cycles"] != repeats*turns or not math.isfinite(duration) or duration <= 0):
            raise ValueError("A candidate has incomplete or invalid measured timing")
        costs.append(duration/item["cycles"])
    count=len(labels)*repeats*(turns+warmups)
    measured=sum(result["candidates"][label]["total_including_prefill_seconds"] for label in labels)
    slowest=max(costs)
    t0,t1=marker.stat().st_mtime_ns,summary.stat().st_mtime_ns
    elapsed=(t1-t0)/1e9
    # Original native filesystem timestamps cover interpreter/model startup, all
    # candidate loads, warmups and timed cycles. If their order was lost during
    # a copy, reserve a full 12 h allocation through its 11 h 50 m admission floor.
    reliable=math.isfinite(elapsed) and elapsed>0 and elapsed+1>=measured
    return {"status":"passed","seconds_per_cycle":max(slowest,elapsed/count) if reliable else slowest,
            "timing_source":"attempt-marker to completed summary" if reliable else "inclusive timed cycles",
            "whole_allocation_fallback":not reliable,"prior_cycles_including_warmup":count,
            "attempt_mtime_ns":t0,"summary_mtime_ns":t1,"prior_seconds":elapsed,
            "summary_sha256":evidence["summary_sha256"],"gpu_uuid":evidence["gpu_uuid"]}


def write_bound(output,reference,axes,requested,observations,multiplier):
    evidence={}
    for axis in axes:
        evidence[axis]={}
        for law in ("greedy","stochastic"):
            costs=observations[axis][law]
            rate=max(c["seconds_per_cycle"] for c in costs)
            estimate=math.ceil(multiplier*rate*requested[axis])+600
            full=any(c["whole_allocation_fallback"] for c in costs)
            evidence[axis][law]={"required_seconds":max(3600,estimate,42600 if full else 0),
                "requested_cycles_including_warmup":requested[axis],"seconds_per_cycle":rate,
                "complete_allocated_law_observations":costs}
    record={"status":"passed","references":reference,"scheduling_multiplier":multiplier,"axes":evidence}
    if output.exists():
        if read(output)!=record:
            raise ValueError("A completed panel reservation differs from its original evidence")
    else:
        write_json(output,record)
    return record


def pilot_bounds(root,axes,requested,output):
    observed={law:[] for law in ("greedy","stochastic")}
    references={}
    for cap in (8,32,128):
        run=root/f"study-v1/10k/b-a{cap}-s42"
        for law in observed:
            folder=run/("selection-"+law)
            receipt=folder/"completed-law.json"
            meta=read(receipt)
            cost=law_cost(folder,meta["evidence"])
            observed[law].append(cost)
            references[f"a{cap}-{law}"]=sha_file(receipt)
    return write_bound(output,references,axes,requested,{axis:observed for axis in axes},1.25)


def bounds(reference, axes, requested, output, *, multiplier):
    decision=read(reference/"decision.json")
    if decision["status"]!="measured":
        raise ValueError("Use a complete paired pilot decision to estimate panel durations")
    observed={axis:{law:[law_cost(reference/(axis+"-"+law),decision["coverage"][axis][law])]
                    for law in ("greedy","stochastic")} for axis in axes}
    return write_bound(output,{str(reference):sha_file(reference/"decision.json")},axes,requested,observed,multiplier)
