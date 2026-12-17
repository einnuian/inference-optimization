"""Compare both admission rules for 24 requests sharing one time of arrival."""
from __future__ import annotations

import math

from .queue_plan import EVALUATION, QUARTETS, trial_order


def summary(values):
    n = len(values)
    return dict(mean=math.fsum(values)/n,p95=sorted(values)[math.ceil(.95*n)-1])


def timeline(rows,common):
    """Concatenate synchronized service intervals in the declared request order."""
    groups = QUARTETS if len(rows)==len(QUARTETS) else [EVALUATION]
    if [r["indices"] for r in rows]!=groups:
        raise ValueError("Expected six ordered groups or one complete queue")
    elapsed = 0.
    result = {}
    for r in rows:
        offset = elapsed if common else 0.
        if not 0<r["seconds"]<math.inf:
            raise ValueError("Invalid service clock")
        for i,(_,a),f,d in zip(r["indices"],r["admitted"],r["first"],r["done"],strict=True):
            if not 0<=a<f<=d<=r["seconds"]:
                raise ValueError("Missing or noncausal request clock")
            result[i] = dict(wait=offset+a,first=offset+f,ready=offset+d)
        elapsed += r["seconds"]
    return result


def summarize(clock):
    return {k:summary([clock[i][k] for i in EVALUATION]) for k in ("wait","first","ready")}


def analyze(rows):
    """Pair latency by prompt within each mirrored pass.

    The second pass times the groups in reverse benchmark order. Both
    reconstructions process the same canonical input order as the refill run.
    """
    records = {}
    for key,row in zip(trial_order(),rows,strict=True):
        if any(row[k]!=v for k,v in key.items()):
            raise ValueError("Changed timed order, method or membership")
        records.setdefault((key["method"],key["repeat"]),{})[tuple(key["indices"])] = row
    results = []
    for (name,repeat),parts in sorted(records.items()):
        groups = [parts[tuple(g)] for g in QUARTETS]
        rolling = parts[tuple(EVALUATION)]
        if [x for g in groups for x in g["ids"]]!=rolling["ids"] or len(rolling["ids"])!=len(EVALUATION):
            raise ValueError("Different rendered replies")
        a = timeline(groups,False)
        b = timeline(groups,True)
        c = timeline([rolling],True)
        paired = {}
        for key in ("wait","first","ready"):
            delta = [b[i][key]-c[i][key] for i in EVALUATION]
            paired[key] = dict(mean_seconds_saved=math.fsum(delta)/len(delta),
                               earlier=sum(d>0 for d in delta),later=sum(d<0 for d in delta),
                               same=delta.count(0.))
        barrier = math.fsum(r["seconds"] for r in groups)
        results.append(dict(method=name,repeat=repeat,requests=len(EVALUATION),
                            separate_arrivals=summarize(a),common_grouped=summarize(b),
                            common_refill=summarize(c),paired=paired,
                            grouped_seconds=barrier,refill_seconds=rolling["seconds"],
                            service_seconds_saved=barrier-rolling["seconds"]))
    return results
