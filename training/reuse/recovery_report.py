"""Measure the value of training at missed edges on fixed Qwen answers."""
from __future__ import annotations

from collections import Counter
import math
import os

from ..candidate_retention import sha_file, write_json
from .leaf_report import paired, resample
from .paired import export
from .recovery_value import KINDS, REPAIRS, boundaries, minimum_work, repair
from .route_inputs import CAP, TRAIN, arguments, math_tables, compact_tables

RATES = (.1, .25, .5, 1.)


def inspect(events):
    baseline = repair(events,0.)
    bound = minimum_work(events)
    n = round(baseline.work)
    if baseline.work!=n or bound>n:
        raise ArithmeticError("Invalid deterministic route")
    counts = Counter(e.kind for e,q in zip(events,baseline.reach[:-1],strict=True) if q)
    if sum(counts.values())!=n or counts["terminal"]!=int(n>0):
        raise ArithmeticError("Every complete route must end once")
    out = dict(anchors=len(events),base=n,minimum=bound,**{k:counts[k] for k in KINDS})
    for k in REPAIRS:
        changes = [baseline.benefit[i] for i,e in enumerate(events) if e.kind==k and baseline.reach[i]]
        out[k+"_save"] = sum(x>0 for x in changes)
        out[k+"_same"] = sum(x==0 for x in changes)
        out[k+"_hurt"] = sum(x<0 for x in changes)
        out[k+"_net"] = int(sum(changes))
    for rate in RATES:
        for k in (*REPAIRS,"both"):
            estimate = repair(events,rate,REPAIRS if k=="both" else (k,))
            if estimate.work+1e-8<bound:
                raise ArithmeticError("Randomized intervention beats the lower bound")
            out[f"{k}_{round(rate*100)}"] = estimate.work
    return out


def aggregate(rows):
    if not rows or len({x["case"] for x in rows})!=len(rows):
        raise ValueError("Missing or duplicate prompt")
    weights = resample([x["stratum"] for x in rows])
    base = [x["base"] for x in rows]
    totals = {k:sum(x[k] for x in rows) for k in rows[0] if k not in ("case","stratum")}
    result = []
    for field in ["minimum"]+[f"{k}_{round(p*100)}" for p in RATES for k in (*REPAIRS,"both")]:
        test = [x[field] for x in rows]
        d = paired(base,test,weights)
        # Paired estimates are expected call counts conditional on a fixed trajectory.
        result.append(dict(rule=field,requests=len(rows),base=sum(base),expected=math.fsum(test),**d))
    return totals,result


def study(model,split,cap,items):
    items = sorted(items,key=lambda x:x.key)
    rows,totals,effects,trajectories = [],[],[],[]
    for nodes in (15,31):
        code = dict(model=model,split=split,horizon=cap,nodes=nodes)
        individual = []
        for item in items:
            events = boundaries(item,nodes)
            rec = inspect(events)
            if nodes==31 and rec["base"]!=item.limits["original"]:
                raise ArithmeticError("Changed fixed-tree call count")
            individual.append(dict(case=item.key,stratum=item.stratum,**rec))
            # This compact private file lets later training reconstruct the signal
            # without another read of the frozen score grids or model outputs.
            trajectories.append(dict(**code,case=item.key,steps=" ".join(str(e.step) for e in events),
                                     kinds="".join(e.kind[0] for e in events)))
        summary,pairs = aggregate(individual)
        rows.extend(dict(**code,**r) for r in individual)
        totals.append(dict(**code,**summary))
        effects.extend(dict(**code,**r) for r in pairs)
    return rows,totals,effects,trajectories


def main():
    args = arguments()
    if args.cohort=="math":
        tables,source = math_tables(args)
        sets = [(k,"math",cap,xs) for (k,cap),xs in sorted(tables.items())]
    else:
        order,source = compact_tables(args)
        sets = [("compact","train",CAP,order[:TRAIN]),("compact","validation",CAP,order[TRAIN:])]
    out = {k:[] for k in ("cases","totals","effects","trajectories")}
    for model,split,cap,items in sets:
        for key,records in zip(out,study(model,split,cap,items),strict=True):
            out[key].extend(records)
        print("RECOVERY",model,split,cap,len(items),flush=True)
    args.out.mkdir(parents=True,exist_ok=False)
    files = {}
    for name,records in out.items():
        path = args.out/(name+".csv")
        path.write_text(export(records))
        files[name] = dict(count=len(records),sha256=sha_file(path))
    write_json(args.out/"complete.json",dict(release=os.environ["REUSE_COMMIT"],source=source,
               job=os.environ["SLURM_JOB_ID"],files=files,rates=list(RATES),model="one-token-v1"))
    print("COMPLETE",files,flush=True)


if __name__=="__main__":
    main()
