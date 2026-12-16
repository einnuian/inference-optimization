"""Transfer Compact's shared shortlist to DSpine on identical complete answers."""
from __future__ import annotations

from collections import Counter

import torch

from .best import reference
from .extension import visits
from .fork import progress_on_reference
from .full_grid import proposals
from .grid import label
from .pool_codes import finish, seed
from .pool_replay import alternatives, prediction
from .pool_tree import POOL, Pool, choose, narrow, progress
from .spine import transition_scores
from .tree import Proposal

D_RULES = ("original","base","base_mass","greedy_mass","marginal","marginal_mass","wide")
C_RULES = ("recursive","parallel","wide","base","base_mass","greedy","greedy_mass",
           "marginal","marginal_mass","path","distribution")


def spine_pool(bridge, scores, stash, ids, k=POOL):
    """Use the usual DSpine tie order and raw feature writes with a wider list."""
    if scores.ndim != 2 or scores.size(0) != 31 or not 16 <= k <= scores.size(1):
        raise ValueError("A full DSpine proposal and at least 16 tokens are required")
    cand = scores.argsort(dim=-1,descending=True,stable=True)[:,:k].sort(-1).values
    raw = transition_scores(stash,bridge.norm,cand,ids,bridge.head,bridge.tg,bridge.tsv,bridge.bias)
    scaled = (raw-raw.amax(-1,keepdim=True))/stash[1][1:,None,None].clamp_min(1e-6)
    return Pool(cand[None],scores.gather(-1,cand)[None],scaled.float()[None])


class Observe(Proposal):
    """Retain the forward inputs only until the current round has been evaluated."""
    def __init__(self, base, k):
        super().__init__(base, "tree-best31-flex", depth=31)
        self.k = k

    def select(self, scores, stash, ids):
        original = super().select(scores,stash,ids)
        self.pool = spine_pool(self.base,scores,stash,ids,self.k)
        return original


def spine_options(grid,pool):
    orig, raw = grid
    result = {"original":(orig,raw.log_softmax(-1))}
    for rule in ("base","greedy","marginal"):
        keep = choose(pool,rule)
        for preserve in (False,True):
            key = rule+("_mass" if preserve else "")
            if key in D_RULES:
                result[key] = narrow(pool,keep,preserve=preserve)
    if not torch.equal(result["base"][0],orig):
        raise ArithmeticError("The new pool lost the original base list")
    result["wide"] = pool.tokens,pool.logits.log_softmax(-1)
    return result


def compact_options(draft,base,token,k=POOL):
    head = draft.markov_head
    result = {name:(ids,lp) for name,ids,lp in alternatives(head,base,token,k)}
    initial = seed(head,base,token)
    for rule in ("path","distribution"):
        grid = finish(head,base,token,initial,rule)
        result[rule] = grid.candidates,grid.scores.log_softmax(-1)
    return result


def paths(table, answer, rules, at):
    """Visit the union of independent paths. Check the common reference at each start."""
    n = len(answer)-1
    labels = table["target"]
    if (n < 1 or len(labels) != n or len(set(rules)) != len(rules)):
        raise ValueError("One original grid per nonterminal token is required")
    lp = table["scores"].float().log_softmax(-1)
    original = progress_on_reference(reference(lp,31),labels,torch.arange(n,0,-1)).tolist()
    next_at = {key:0 for key in rules}
    trace = {key:[] for key in rules}
    audit = Counter()
    while (i:=min(next_at.values())) < n:
        options = at(i)
        if tuple(options) != rules:
            raise ValueError("Different policy order or membership")
        ids, prob = options[rules[0]]
        if (not torch.equal(ids[0],table["candidates"][i]) or not torch.equal(prob[0],lp[i])):
            raise ArithmeticError("The underlying proposal changed at a visited prefix")
        audit["starts"] += 1
        if rules == D_RULES:
            audit["widened_rounding"] += int(not torch.equal(options["base"][1],prob))
        for key in rules:
            if next_at[key] != i:
                continue
            ids, prob = options[key]
            if (ids.size(0)!=1 or ids.size(1)!=labels.size(1) or (ids.diff(dim=-1)<=0).any()
                    or ids.size(-1) != prob.size(-1)):
                raise ValueError("Invalid candidate list")
            truth = label(ids[0],answer[i+1:])[None]
            step = int(progress(prob,truth,torch.tensor([n-i]),31)[0])
            if not 1 <= step <= min(n-i,labels.size(1)+1):
                raise ValueError("Invalid advance")
            missing = ("end" if step==n-i else "depth" if step>truth.size(1)
                       else "absent" if truth[0,step-1]<0 else "pruned")
            trace[key].append([i,step,missing])
            next_at[key] += step
    desired = [[i,original[i]] for i in visits(original)]
    if [x[:2] for x in trace[rules[0]]] != desired or set(next_at.values()) != {n}:
        raise ArithmeticError("The original route changed or a replay ended early")
    return dict(paths=trace,checks=dict(audit))


def compare_spine(draft,hidden,prompt,answer,t,k=POOL):
    saved = draft.refiner
    if saved.depth != 31 or saved.divisor != 1. or saved.slot_scale is not None:
        raise ValueError("Use the original DSpine 31-position control")
    draft.refiner = Observe(saved.base,k)
    try:
        replay = proposals(draft,hidden,prompt,answer)
        def at(i):
            original = replay(i)
            return spine_options(original,draft.refiner.pool)
        return paths(t,answer,D_RULES,at)
    finally:
        draft.refiner = saved


def compare_compact(draft,hidden,prompt,answer,t,k=POOL):
    x = torch.stack([hidden[i+1][0] for i in draft.model.c.taps])
    if x.size(1)!=len(prompt)+len(answer)-1:
        raise ValueError("The Compact history is incomplete")
    def at(i):
        token = torch.tensor([answer[i]])
        base = prediction(draft,x[:,:len(prompt)+i],token)
        return compact_options(draft,base,token,k)
    return paths(t,answer,C_RULES,at)
