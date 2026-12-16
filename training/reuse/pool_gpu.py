"""Compare Compact proposal graphs with the same 31-node Qwen verifier."""
from __future__ import annotations

import math

import torch

from . import history_benchmark as history
from . import pool_codes
from .best import audit, reference
from .compact_graph import CapturedTree
from .mtp_tree import propose
from .pool_tree import KEEP, POOL, choose, compact_pool, narrow

KEY = "matched-4608"
BASELINE = "graph-tree-best-d7-w31-flex-shared"
RULES = ("recursive", "parallel", "greedy", "greedy_mass", "marginal", "marginal_mass",
         "path", "distribution")
METHODS = {BASELINE if r == "recursive" else f"graph-tree-{r}-d7-w31-flex-shared":r for r in RULES}
STUDY = {KEY:tuple(METHODS)}
PRIMARY = ("recursive","marginal_mass")
BLOCKS, REPLAYS = 16, 24


def ranked(head, base, anchor, rule, pool_size=POOL):
    """Choose the shortlist and return the log weights for the common search."""
    if rule not in RULES:
        raise ValueError("Unknown shortlist rule")
    if rule in ("recursive","parallel"):
        grid = propose(head,base,anchor,rule)
    elif rule in ("path","distribution"):
        grid = pool_codes.estimate(head,base,anchor,rule)
    else:
        pool = compact_pool(head,base,anchor,pool_size)
        which = choose(pool,rule.removesuffix("_mass"))
        return narrow(pool,which,preserve=rule.endswith("_mass"))
    return grid.candidates,grid.scores.log_softmax(-1)


class PoolSearch:
    def __init__(self,rule):
        self.rule = rule
        self.rows = 31

    def select(self,head,base,anchor):
        self.candidates,self.logp = ranked(head,base,anchor,self.rule)
        if base.is_cuda:
            from .best_kernel import from_logp
            self.tree = from_logp(self.logp.contiguous(),self.rows)
        else:
            self.tree = reference(self.logp,self.rows)
        return self.tree.tokens(self.candidates)


def drafts(model,target,*,capture=True):
    group = {}
    for name,rule in METHODS.items():
        draft = CapturedTree(model,target,history.ORIGINAL)
        draft.refiner, draft.policy = PoolSearch(rule),name
        if capture:
            draft.capture()
        group[name] = draft
    return group


def order(index,block):
    """Rotate every method through every block position and reverse the second half."""
    if index not in (0,1) or not 0 <= block < BLOCKS:
        raise ValueError("Unexpected warmup prefix or timing block")
    keys = list(METHODS)
    pivot = (index+block)%len(keys)
    result = keys[pivot:]+keys[:pivot]
    return result if block < BLOCKS//2 else result[::-1]


def verify_choice(selector,ids):
    cand, logp = selector.candidates,selector.logp
    if (cand.shape!=(1,7,KEEP) or (cand.diff(dim=-1)<=0).any() or logp.shape!=(1,7,KEEP,KEEP)
            or not torch.isfinite(logp).all() or logp.max()>0):
        raise ValueError("Invalid Compact candidate IDs or scores")
    mass = logp.exp().sum(-1)
    if (mass.max()>1.00001 or (not selector.rule.endswith("_mass") and mass.min()<.99999)):
        raise ValueError("Incorrect transition normalizer")
    expected = audit(selector.tree,logp)
    if not torch.equal(ids.cpu(), expected.tokens(cand.cpu())):
        raise ValueError("Different selected tokens")
    history.explicit(ids,selector.tree)


def compare_grid(selector,control):
    cand, logp = control
    if not torch.equal(selector.candidates,cand) or not torch.equal(selector.logp,logp):
        raise ValueError("Graph selection differs from direct execution")


def eager(group):
    """Recreate all lists from a common uncaptured Compact forward pass."""
    from .pool_replay import alternatives
    d = group[BASELINE]
    memory = d.model.memory(d.views)
    base = d.logits(d.model(memory,d.length,d.embed(d.anchor)))
    result = {k:(ids,p) for k,ids,p in alternatives(d.markov_head,base,d.anchor)}
    for k,ids,p in pool_codes.variants(d.markov_head,base,d.anchor,KEEP):
        if k in result:
            a,b = result[k]
            if not torch.equal(ids,a) or not torch.equal(p,b):
                raise ValueError("The two reference controls disagree")
        result[k] = ids,p
    return result


def time_graphs(group,index):
    """CUDA events bracket only draft graph replays, including search."""
    for draft in group.values():
        for _ in range(3):
            draft.graph.replay()
    torch.cuda.synchronize()
    events = []
    for block in range(BLOCKS):
        for key in order(index,block):
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            graph = group[key].graph
            start.record()
            for _ in range(REPLAYS):
                graph.replay()
            stop.record()
            events.append((block,key,start,stop))
    torch.cuda.synchronize()
    return [dict(prefix=index,block=b,method=k,replays=REPLAYS,us=1000*a.elapsed_time(z)/REPLAYS)
            for b,k,a,z in events]


def validate(records):
    expected = [(i,b,k) for i in range(2) for b in range(BLOCKS) for k in order(i,b)]
    if ([(r["prefix"],r["block"],r["method"]) for r in records] != expected
            or any(r["replays"] != REPLAYS or not 0 < r["us"] < math.inf for r in records)):
        raise ValueError("Incomplete or invalid draft graph evidence")


def checks(group,target,warm):
    if len(warm) != 2 or list(group) != list(METHODS) or len({id(d.model) for d in group.values()}) != 1:
        raise ValueError("Two common prefixes and shared Compact weights required")
    records = []
    for j,(_,prompt) in enumerate(warm):
        n = prompt.size(1)
        pos = target.all_pos[None]
        out = target(prompt,pos[:,:n],target.make_cache(),True,True,logits_to_keep=1)
        tokens = torch.cat((prompt,out.logits[:,-1].argmax(-1,keepdim=True)),1)
        snapshots = {}
        for key,draft in group.items():
            draft.begin(tokens,out,pos,n)
            block,_ = draft.propose(tokens,n)
            verify_choice(draft.refiner,block.ids)
            snapshots[key] = block.ids.clone()
        controls = eager(group)
        for key,draft in group.items():
            compare_grid(draft.refiner,controls[METHODS[key]])
        records.extend(time_graphs(group,j))
        for key,draft in group.items():
            verify_choice(draft.refiner,draft.output)
            if not torch.equal(snapshots[key],draft.output):
                raise ValueError("Replaying the same prefix changed the draft")
    validate(records)
    return records
