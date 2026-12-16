"""Reconstruct every request admission, verification, and completion from raw records."""
from __future__ import annotations

import math

from .queue_decode import check_shape
from .tree import audit_tree


def valid(t):
    return type(t) in (float, int) and math.isfinite(t)


def reconstruct(row, count, mode, widths, cap, eos, *, audit=False, limit=None):
    check_shape(mode, widths)
    if (count<=0 or any(len(row[k])!=count for k in ("ids","owners","steps","admitted","first","done"))
            or not valid(row["seconds"]) or row["seconds"]<=0
            or limit is not None and (audit or count>4 or not 1<=len(row["rounds"])<=limit)):
        raise ValueError("A record has an invalid request count, clock or probe length")
    steps, ids = row["steps"], row["ids"]
    clock, seconds = 0., row["seconds"]
    for i,(answer,seq) in enumerate(zip(ids,steps,strict=True)):
        arrival = row["admitted"][i][1]
        first, done = row["first"][i], row["done"][i]
        end = len(answer)==cap or bool(answer) and answer[-1] in eos
        if (not 0<len(answer)<=cap or any(type(x) is not int or not 0<=x<151936 for x in answer)
                or any(x in eos for x in answer[:-1]) or not end and limit is None
                or not all(valid(t) for t in (arrival, first)) or not 0<=arrival<first<=seconds
                or end!=(done is not None) or end and (not valid(done) or not first<=done<=seconds)):
            raise ValueError("Invalid tokens, truncation or response clock")
        token_count = 1
        for j, event in enumerate(seq):
            k, hits, advance, reused = event[:4]
            if (len(event)!=(7 if audit else 4)
                    or any(type(x) is not int for x in event[:4]) or reused!=0
                    or not 0<=hits<=min(k,31) or advance<1 or advance not in (hits, hits+1)
                    or (j+1<len(seq) or not end) and advance!=hits+1):
                raise ValueError("Invalid tree match count")
            token_count += advance
            if audit:
                guesses, top, parents = event[4:]
                if (len(guesses)!=k or len(parents)!=k or len(top)!=k+1
                        or any(type(t) is not int or not 0<=t<151936 for t in guesses+top)
                        or any(type(p) is not int or not 0<=p<=z for z,p in enumerate(parents))
                        or len(set(zip(guesses,parents)))!=k
                        or mode!="tree" and parents!=list(range(k))):
                    raise ValueError("Invalid labels or graph topology")
                depth = [0]
                for p in parents:
                    depth.append(depth[p]+1)
                if max(depth)>31:
                    raise ValueError("Unexpected proposal depth")
        if token_count!=len(answer):
            raise ValueError("Wrong number of generated tokens")
        if audit:
            audit_tree(seq, answer, eos, cap)
    issued = 0
    active = {}
    consumed = [0]*count
    for at in range(len(row["rounds"])+1):
        for owner in range(4):
            while owner not in active and issued<count:
                t, time_in = row["admitted"][issued]
                if (type(t) is not int or t!=at or row["owners"][issued]!=owner or
                        type(row["owners"][issued]) is not int or time_in<clock):
                    raise ValueError("Changed input order or delayed slot refill")
                if steps[issued]:
                    active[owner] = issued
                elif row["done"][issued] is None:
                    raise ValueError("Missing first decode step")
                clock = row["first"][issued] if steps[issued] else row["done"][issued]
                issued += 1
        if at==len(row["rounds"]):
            break
        n, width, begin, finish = row["rounds"][at]
        if (type(n) is not int or not 1<=n<=4 or len(active)!=n or type(width) is not int
                or width!=widths[n-1] or not all(valid(v) for v in (begin,finish))
                or not clock<=begin<finish<=seconds or limit is not None and n!=count):
            raise ValueError("Unregistered occupancy, width or round duration")
        clock = begin
        for owner in sorted(active):
            i = active[owner]
            if steps[i][consumed[i]][0]+1!=width:
                raise ValueError("Proposal width differs from measured graph")
            consumed[i] += 1
            if consumed[i]==len(steps[i]):
                if (time_out:=row["done"][i]) is not None:
                    if not clock<=time_out<=finish:
                        raise ValueError("Completion outside the final verification")
                    clock = time_out
                del active[owner]
        clock = finish
    if (active or issued!=count or consumed!=list(map(len,steps))
            or limit is not None and len(row["rounds"])<limit and all(t is None for t in row["done"])):
        raise ValueError("Incomplete service or incomplete probe")
    return [[s[:4] for s in trace] for trace in steps]
