"""Reconstruct fixed-width service times from individual path lengths."""
from __future__ import annotations

import argparse
import csv
import heapq
from pathlib import Path

from ..candidate_retention import sha_file
from .hardware_width import SCHEDULES
from .paired import export

HASHES = {
    "quartets-flex-math-14456941.csv": "6846a08ce7737f02505c4724566f467fda67818583e30d980b991f594b90160f",
    "quartets-flex-short-14456942.csv": "aa0515cfadd1ab9236776e12a329592f56e47114fed09784bea3159d8c681119",
    "quartets-math-14457102.csv": "6e3a334fd1c315049db1f76197f87c5f45908ad3b7e509f7d076bf35a0dfac2b",
    "quartets-short-14457103.csv": "831f78f924fc3d7998b8815b15672221c91b662b93c42601c8ebc733c86023f8",
    "arrivals-math-14457199.csv": "aa32854f6e34520acc02911e8bfd83de51c9f46dabf098cd954acf785dfd5042",
}


def records(directory,name):
    path = directory/name
    if sha_file(path)!=HASHES[name]:
        raise ValueError("Changed CPU results")
    with path.open() as stream:
        for row in csv.DictReader(stream):
            yield {k:int(v) if v.isdigit() else v for k,v in row.items()}


def timing(work,wave):
    """All 24 arrive at zero. Each wave waits for the previous wave to finish."""
    if (len(work)!=24 or wave not in (4,8,12,24)
            or any(type(n) is not int or n<0 for n in work)):
        raise ValueError("Missing or invalid service times")
    ends = [0]*4
    done = []
    waiting = []
    for i,calls in enumerate(work):
        if not i%wave:
            ends = [max(ends)]*4
        start = ends[0]
        finish = start+calls
        heapq.heapreplace(ends,finish)
        waiting.append(start)
        done.append(finish)
    return dict(rounds=max(done),wait=sum(waiting),completion=sum(done))


def verify_counts(row):
    counts = [row[f"live_{k}"] for k in range(1,5)]
    active = sum(k*x for k,x in enumerate(counts,1))
    work = sum(k*x*w for k,(x,w) in enumerate(zip(counts,SCHEDULES[row["schedule"]],strict=True),1))
    if (min(counts)<0 or row["rounds"]!=sum(counts) or row["active"]!=active or row["rows"]!=work):
        raise ValueError("Occupancy disagrees with work")


def compare(directory):
    first = {}
    for suffix,short in (("math-14457102",False),("short-14457103",True)):
        rows = list(records(directory,f"quartets-{suffix}.csv"))
        if len(rows)!=(32 if short else 24)*len(SCHEDULES):
            raise ValueError("Missing width comparison")
        for r in rows:
            verify_counts(r)
            ends = [r[f"finish_{k}"] for k in range(4)]
            if max(ends)!=r["rounds"] or sum(ends)!=r["active"]:
                raise ArithmeticError("Changed group completion time")
            key = short,r["model"],r["horizon"],r["schedule"],r["group"]
            if key in first:
                raise ValueError("Repeated group")
            first[key] = r
    for suffix,short in (("math-14456941",False),("short-14456942",True)):
        for r in records(directory,f"quartets-flex-{suffix}.csv"):
            if r["rule"]!="fixed":
                continue
            key = short,r["model"],r["horizon"],"fixed"+str(r["base"]),r["group"]-128*short
            if any(r[k]!=first[key][k] for k in ("rounds","active","rows","tokens","lower",
                                                  "finish_0","finish_1","finish_2","finish_3")):
                raise ArithmeticError("Fixed controls disagree across studies")
    seen = set()
    for r in records(directory,"arrivals-math-14457199.csv"):
        verify_counts(r)
        model,method,wave,reverse,shift = [r[k] for k in ("model","schedule","arrivals","reverse","first")]
        key = model,method,wave,reverse,shift
        if (key in seen or reverse not in (0,1) or shift not in range(0,24,4)
                or r["wait"]+r["active"]!=r["completion"]):
            raise ArithmeticError("Repeated case or unmatched service")
        seen.add(key)
        if not method.startswith("fixed"):
            continue
        order = list(range(24))
        if reverse:
            order.reverse()
        order = order[shift:]+order[:shift]
        work = [first[False,model,2048,method,i//4][f"finish_{i%4}"] for i in order]
        # The stored arrival screen resets the waiting clock at every wave.
        separate = [timing_wave(work[i:i+wave]) for i in range(0,24,wave)]
        joined = timing(work,wave)
        if (joined["rounds"]!=r["rounds"] or sum(work)!=r["active"]
                or sum(wait for _,wait in separate)!=r["wait"]
                or sum(steps for steps,_ in separate)!=r["rounds"]):
            raise ArithmeticError("Work differs from independent fixed-width scheduling")
        yield dict(model=model,schedule=method,reverse=reverse,first=shift,wave=wave,**joined)
    if len(seen)!=2*len(SCHEDULES)*12*4:
        raise ValueError("Incomplete arrival study")


def timing_wave(work):
    free = [0]*4
    waiting = 0
    for value in work:
        pos = free.index(min(free))
        waiting += free[pos]
        free[pos] += value
    return max(free),waiting


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(export(list(compare(parser.parse_args().folder))),end="")
