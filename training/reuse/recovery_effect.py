"""Account for every changed Qwen call when a new model changes many proposals."""
from __future__ import annotations

from collections import Counter

from .extension import visits


def remaining(steps):
    """Count baseline calls from every possible start, including unvisited starts."""
    n = len(steps)
    calls = [0]*(n+1)
    for i in reversed(range(n)):
        a = steps[i]
        if type(a) is not int or not 1<=a<=n-i:
            raise ValueError("Noncausal advance or exit past a reply")
        calls[i] = 1+calls[i+a]
    return calls


def account(baseline,candidate):
    """Use the baseline continuation as a common measure of progress.

    At each start i actually reached by the candidate, let a and b denote the
    two advances. The local saving V(i+a)-V(i+b) equals V(i)-1-V(i+b).
    The latter terms telescope over consecutive starts on the candidate path.
    This attribution can include changes to arbitrarily many tokens at once.
    """
    if len(baseline)!=len(candidate):
        raise ValueError("Use exactly the same reply for both sets of advances")
    v,u = remaining(baseline),remaining(candidate)
    counts = Counter()
    net = 0
    for i in visits(candidate):
        a,b = baseline[i],candidate[i]
        change = "longer" if b>a else "shorter" if b<a else "equal"
        saved = v[i+a]-v[i+b]
        outcome = "save" if saved>0 else "add" if saved<0 else "tie"
        counts[f"{change}_{outcome}"] += 1
        counts[f"{change}_saved"] += saved
        net += saved
    if v[0]-u[0]!=net:
        raise ArithmeticError("Inconsistent savings on the candidate path")
    return dict(original=v[0],candidate=u[0],saved=net,changes=dict(counts))
