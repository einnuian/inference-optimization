"""Choose the verification width on eight prompts and evaluate on 24 separate prompts."""
from __future__ import annotations

import math
from pathlib import Path

from .artifacts import digest
from .joint import order_for
from .math_panel import CAP
from .native_panel import requests
from .packet_layout import CAPACITY
from .queue_audit import reconstruct
from .queue_decode import CHAIN, SERIAL, check_shape
from .width_switch import options

CALIBRATION = list(range(8))
EVALUATION = list(range(8, 32))
QUARTETS = [EVALUATION[j:j+4] for j in range(0, 24, 4)]
PROBE = 6
PROBE_CAP = 1 + 32*PROBE
FIXED = ("fixed8", "fixed16", "fixed32")
CONTROLS = {"serial": SERIAL, "chain": CHAIN,
            **{f"fixed{k}": (k,)*4 for k in options(4)},
            "last48": (48, 32, 32, 32), "last64": (64, 32, 32, 32),
            "total128": (64, 64, 32, 32)}


def layout(name, widths):
    mode = name if name in ("serial", "chain") else "tree"
    check_shape(mode, widths)
    return mode


def register(root, study):
    data = requests(root, study, 32, "dspine-depth", mirrored=True)
    if (data["labels"] != list(map(str, range(32))) or data["cap"] != CAP
            or len({tuple(x) for x in data["inputs"]}) != 32
            or max(map(len, data["warm"] + data["inputs"])) + CAP + 63 > CAPACITY):
        raise ValueError("Changed input order, panel, or capacity")
    data.pop("mirrored")
    data.update(profile="active-width-v1", revision=Path(data["paths"]["dspine"]).name,
                capacity=CAPACITY, calibration=CALIBRATION, evaluation=EVALUATION, limit=PROBE,
                controls={k: list(v) for k,v in CONTROLS.items()})
    return data


def mirrored(schedule):
    for repeat in (0, 1):
        for j, (indices, name) in enumerate(reversed(schedule) if repeat else schedule):
            yield dict(repeat=repeat, order=j, indices=indices, method=name)


def probes():
    """Each width sees every calibration input equally often at each occupancy."""
    schedule = []
    for n in range(1, 5):
        for j in range(0, len(CALIBRATION), math.gcd(n, len(CALIBRATION))):
            group = [CALIBRATION[(j+k)%len(CALIBRATION)] for k in range(n)]
            schedule.extend((group, w) for w in order_for(options(n), group, 0))
    yield from mirrored(schedule)


def probe_widths(key):
    widths = [32]*4
    widths[len(key["indices"])-1] = key["method"]
    check_shape("tree", widths)
    return widths


def trial_order():
    names = list(CONTROLS) + ["profiled"]
    yield from mirrored([(g,k) for g in QUARTETS + [EVALUATION]
                         for k in order_for(names, g, 0)])


def header(data, key):
    return dict(key, prompts=digest([data["inputs"][j] for j in key["indices"]]))


def confirm(data, key, row):
    if any(row[k] != value for k,value in header(data, key).items()):
        raise ValueError("Changed method, order, or prompt")


def select(data, reference, rows):
    """Minimize total synchronized decode time per emitted token at each load."""
    if len(reference) != len(CALIBRATION):
        raise ValueError("Missing calibration references")
    for j, r in enumerate(reference):
        confirm(data, dict(method="serial", indices=[j]), r)
        reconstruct(r, 1, "serial", SERIAL, PROBE_CAP, data["eos"], audit=True)
    totals, traces = {}, {}
    for key,r in zip(probes(), rows, strict=True):
        confirm(data,key,r)
        group, w = key["indices"], key["method"]
        n = len(group)
        steps = reconstruct(r,n,"tree",probe_widths(key),PROBE_CAP,data["eos"],limit=PROBE)
        for i,seq,ids in zip(group, steps, r["ids"], strict=True):
            if reference[i]["ids"][0][:len(ids)] != ids:
                raise ArithmeticError("Calibration drift from serial Qwen")
            if traces.setdefault((tuple(group),w,i),seq) != seq:
                raise ArithmeticError("Calibration trace changed across repeats")
        total = totals.setdefault((n,w), dict(live=n, width=w, tokens=0, rounds=0,
                                                decode=0., service=0.))
        total["tokens"] += sum(len(v)-1 for v in r["ids"])
        total["rounds"] += len(r["rounds"])
        total["decode"] += r["rounds"][-1][3]-r["rounds"][0][2]
        total["service"] += r["seconds"]
    chosen = [min(options(n), key=lambda w: (totals[n,w]["decode"]/totals[n,w]["tokens"],w))
              for n in range(1,5)]
    check_shape("tree",chosen)
    policies = {k:list(v) for k,v in CONTROLS.items()}
    return dict(policies=dict(policies, profiled=chosen),
                totals=[totals[k] for k in sorted(totals)],
                reference_seconds=sum(r["seconds"] for r in reference),
                probe_seconds=sum(t["service"] for t in totals.values()))
