"""Check every timed token against individual Qwen and recompute service costs."""
from __future__ import annotations

from collections import Counter
import itertools
import math

from .queue_audit import reconstruct
from .queue_decode import SERIAL
from .queue_plan import EVALUATION, FIXED, QUARTETS, confirm, layout, trial_order


def reconcile(data, policies, single, timings, audits):
    """Use a full untimed path per method and arrival pattern to validate both repeats."""
    cap,eos = data["cap"],data["eos"]
    truth,traces = {},{}
    for i,r in zip(EVALUATION,single,strict=True):
        confirm(data,dict(method="serial",indices=[i]),r)
        reconstruct(r,1,"serial",SERIAL,cap,eos,audit=True)
        truth[i] = r["ids"][0]

    def check(key,row,audit):
        confirm(data,key,row)
        indices,name = key["indices"],key["method"]
        widths = policies[name]
        mode = layout(name,widths)
        steps = reconstruct(row,len(indices),mode,widths,cap,eos,audit=audit)
        for i,ids,seq in zip(indices,row["ids"],steps,strict=True):
            if truth[i]!=ids:
                raise ArithmeticError(f"Token disagreement with serial Qwen on {i} for {name}")
            # Identical policies must reproduce the same path, including alias controls.
            trace = mode,tuple(widths),tuple(indices),i
            if traces.setdefault(trace,seq)!=seq:
                raise ArithmeticError(f"Acceptance trace changed on {i} for {name}")
    for key,r in zip(trial_order(),timings,strict=True):
        check(key,r,False)
    for key,r in zip((k for k in trial_order() if k["repeat"]==0),audits,strict=True):
        check(key,r,True)
    return [truth[i] for i in EVALUATION]


def summarize(sample,grades):
    n = sum(len(r["ids"]) for r in sample)
    if n!=2*len(EVALUATION) or len(grades)!=len(EVALUATION):
        raise ValueError("Incomplete evaluation")
    tokens = sum(len(ids) for r in sample for ids in r["ids"])
    correct = 2*grades.count("correct")
    seconds = math.fsum(r["seconds"] for r in sample)
    first = [t for r in sample for t in r["first"]]
    done = [t for r in sample for t in r["done"]]
    wait = [t for r in sample for _,t in r["admitted"]]
    rounds = [step for r in sample for step in r["rounds"]]
    by_load = []
    for live in range(1,5):
        part = [(w,b-a) for k,w,a,b in rounds if k==live]
        duration = math.fsum(x for _,x in part)
        by_load.append(dict(live=live,rounds=len(part),rows=sum(w*live for w,_ in part),
                            host_seconds=duration,host_ms=1000*duration/len(part) if part else None))
    return dict(requests=n,tokens=tokens,correct=correct,capped=2*grades.count("capped"),
                seconds=seconds,tokens_s=tokens/seconds,gpu_s_per_1000_tokens=1000*seconds/tokens,
                gpu_s_per_correct=seconds/correct if correct else None,wait_s=math.fsum(wait)/n,
                first_s=math.fsum(first)/n,ready_s=math.fsum(done)/n,
                p95_ready_s=sorted(done)[math.ceil(.95*n)-1],rounds=len(rounds),
                rows=sum(p["rows"] for p in by_load),loads=by_load)


def resamples():
    """Enumerate the exact empirical paired bootstrap of six complete quartets."""
    n = len(QUARTETS)
    for draw in itertools.combinations_with_replacement(range(n),n):
        ways = math.factorial(n)//math.prod(math.factorial(x) for x in Counter(draw).values())
        yield draw,ways


def margins(values,name,reference):
    """Reselect the fastest fixed comparator inside each resample."""
    n = len(QUARTETS)
    if not reference or any(len(row)!=n for row in values.values()):
        raise ValueError("Expected all six quartets and one or more controls")
    def saving(draw):
        def total(k):
            return sum(values[k][i] for i in draw)
        return 100*(1-total(name)/min(map(total,reference)))
    gains = sorted((saving(draw),ways) for draw,ways in resamples())
    if sum(w for _,w in gains)!=n**n:
        raise ArithmeticError("Missing resamples")
    def quantile(p):
        rank = math.ceil(n**n*p)
        for value,count in gains:
            rank -= count
            if rank<=0:
                return value
        raise ArithmeticError("Missing empirical quantile")
    return dict(saving_pct=saving(range(n)),low=quantile(.025),high=quantile(.975))


def compare(timings,selection,grades,calibration_seconds):
    """Keep the 24-request queue descriptive. Pair both repeats in each quartet."""
    results = []
    for size in (4,24):
        groups = QUARTETS if size==4 else [EVALUATION]
        costs = {}
        rows = {}
        for name,widths in selection["policies"].items():
            sample = [r for r in timings if r["method"]==name and len(r["indices"])==size]
            values = [math.fsum(r["seconds"] for r in sample if r["indices"]==group)
                      for group in groups]
            if any(t<=0 for t in values):
                raise ValueError("Absent group or nonpositive time")
            costs[name] = values
            rows[name] = dict(method=name,widths=widths,arrivals=size,groups=len(groups),
                              group_seconds=values,**summarize(sample,grades))
        best = min(FIXED,key=lambda k:rows[k]["seconds"])
        for name,r in rows.items():
            r["best_fixed"] = best
            for label,ref in (("serial",("serial",)),("chain",("chain",)),
                              ("best_fixed",FIXED),("total128",("total128",)),("fixed32",("fixed32",))):
                base = min(rows[k]["seconds"] for k in ref)
                saved = base-r["seconds"]
                stats = (margins(costs,name,ref) if size==4
                         else dict(saving_pct=100*saved/base,low=None,high=None))
                if name=="profiled":
                    stats["break_even_requests"] = (math.ceil(r["requests"]*calibration_seconds/saved)
                                                    if saved>0 else None)
                r["vs_"+label] = stats
            results.append(r)
    return results
