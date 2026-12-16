"""Measure calls on whole replies and account for gains and regressions on each path."""
from __future__ import annotations

from collections import Counter

import numpy as np

from .extension import visits
from .recovery_effect import account, remaining
from .recovery_validation import MODELS, SEARCH

PRIMARY = ("tree31","immediate","future")
CONTRASTS = (("immediate","future"),("rotated","future"),("prefix","future"),
             ("frozen","future"),("frozen","prefix"),("frozen","immediate"),
             ("frozen","rotated"),("prefix","immediate"),("prefix","rotated"),
             ("immediate","rotated"))
DRAWS = 10000
SEED = 20261213


def draws(strata,trials=DRAWS):
    """Resample each source with replacement and share the draws across methods."""
    groups = np.asarray(strata)
    if groups.ndim!=1 or len(groups)<2 or trials<100:
        raise ValueError("Insufficient paired data")
    rng = np.random.default_rng(SEED)
    w = np.zeros((trials,len(groups)),dtype=np.int64)
    for group in np.unique(groups):
        mask = groups==group
        n = int(mask.sum())
        w[:,mask] = rng.multinomial(n,[1/n]*n,trials)
    return w


def comparison(a,b,weights):
    a,b = np.asarray(a),np.asarray(b)
    if (a.shape!=b.shape or a.shape!=(weights.shape[1],) or len(a)<2
            or min(a.min(),b.min())<1 or (weights<0).any() or (weights.sum(1)!=len(a)).any()):
        raise ValueError("One positive call count per registered reply is required")
    sample = 100*(weights@(a-b))/(weights@a)
    omit = 100*((a-b).sum()-(a-b))/(a.sum()-a)
    lo,hi = np.quantile(sample,[.025,.975])
    return dict(control_calls=int(a.sum()),calls=int(b.sum()),saved=int((a-b).sum()),
                saving_pct=100*(a-b).sum()/a.sum(),low=lo,high=hi,
                omit_low=omit.min(),omit_high=omit.max(),wins=int((b<a).sum()),
                ties=int((b==a).sum()),losses=int((b>a).sum()))


def effects(control,candidate):
    changes = Counter()
    for old,new in zip(control,candidate,strict=True):
        changes.update(account(old,new)["changes"])
    result = {}
    for kind in ("longer","shorter","equal"):
        for name in ("save","tie","add","saved"):
            key = kind+"_"+name
            result[key] = changes[key]
    return result


def analyze(rows,refs,trials=DRAWS):
    """Require paired trajectories and all possible starts before tracing actual paths."""
    ids = sorted(refs)
    expected = [(model,i) for model in MODELS for i in ids]
    if [(r["model"],r["i"]) for r in rows]!=expected:
        raise ValueError("Missing, repeated or reordered models or replies")
    weights = draws([refs[i][1]["source"] for i in ids],trials)
    runs = {(r["model"],r["i"]):r for r in rows}
    for key,i in expected:
        r = runs[key,i]
        ref = refs[i][0]
        if (r["source"]!=ref["sha"] or ref["split"]!="validation" or
                set(r["steps"])!=set(SEARCH)):
            raise ValueError("Changed state or policy set")
        for moves in r["steps"].values():
            if (len(moves)!=ref["length"]-1 or not moves
                    or any(type(s) is not int or not 1<=s<=8 for s in moves)
                    or remaining(moves)[0]!=len(visits(moves))):
                raise ValueError("Unexpected or incomplete reply")
        if any(a>b for a,b in zip(r["steps"]["tree15"],r["steps"]["tree31"],strict=True)):
            raise ArithmeticError("A larger best-first tree lost an existing edge")
    tokens = sum(refs[i][0]["length"] for i in ids)
    levels,comparisons,detail = [],[],[]
    for mode in SEARCH:
        paths = {key:[runs[key,i]["steps"][mode] for i in ids] for key in MODELS}
        calls = {key:[len(visits(x)) for x in items] for key,items in paths.items()}
        for key,counts in calls.items():
            levels.append(dict(search=mode,model=key,replies=len(ids),tokens=tokens,
                capped=sum(refs[i][0]["capped"] for i in ids),calls=sum(counts),
                mean_advance=(tokens-len(ids))/sum(counts)))
        for a,b in CONTRASTS:
            result = comparison(calls[a],calls[b],weights)
            code = dict(search=mode,control=a,candidate=b,primary=int((mode,a,b)==PRIMARY))
            comparisons.append(dict(**code,**result))
            events = effects(paths[a],paths[b])
            if (sum(v for k,v in events.items() if k.endswith("_saved"))!=result["saved"]
                    or sum(v for k,v in events.items() if not k.endswith("_saved"))!=result["calls"]):
                raise ArithmeticError("Failure to account for the complete path")
            detail.append(dict(**code,**events))
    return dict(levels=levels,comparisons=comparisons,changes=detail)
