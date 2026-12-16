"""Select a shared token list for a tree by marginalizing provisional predecessors."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .best import reference
from .fork import progress_on_reference
from .mtp_tree import factors, shortlist
from .wide import prefix_maps

POOL = 64
KEEP = 16
RULES = ("base","greedy","marginal")


@dataclass
class Pool:
    tokens: torch.Tensor
    unary: torch.Tensor
    logits: torch.Tensor


def compact_pool(head,base,anchor,k=POOL):
    """Use k base candidates and all k by k transitions with a common predecessor axis."""
    if base.ndim!=3 or base.shape[0]!=len(anchor) or anchor.shape!=(len(anchor),):
        raise ValueError("Expected one current token per block")
    ids = shortlist(base,k)
    unary = base.gather(-1,ids)
    prev = torch.cat([anchor[:,None,None].expand(-1,1,k),ids[:,:-1]],dim=1)
    codes,weights = factors(head,prev)
    chosen = weights.index_select(0,ids.flatten()).view(*ids.shape,-1)
    logits = codes@chosen.transpose(-1,-2)+unary.unsqueeze(-2)
    return Pool(ids,unary,logits.float())


def marginals(transitions):
    """Propagate the entire distribution in a first-order model on the pool."""
    p = transitions[:,0,0]
    result = [p]
    for row in transitions[:,1:].unbind(1):
        p = torch.bmm(p[:,None],row).squeeze(1)
        result.append(p)
    return torch.stack(result,dim=1)


def scan(transitions):
    """Compute the same marginals by parallel products of adjacent transition matrices."""
    x = transitions
    hop = 1
    while hop<x.size(1):
        x = torch.cat([x[:,:hop],x[:,:-hop]@x[:,hop:]],dim=1)
        hop *= 2
    return x[:,:,0]


def choose(pool,rule,keep=KEEP):
    """Select by base score, one greedy path or unconditional probability in the pool."""
    scores = pool.logits
    n,d,k = pool.tokens.shape
    if scores.shape!=(n,d,k,k) or not 1<=keep<=k:
        raise ValueError("Invalid conditional vocabulary")
    if rule=="greedy":
        lane = prefix_maps(scores.argmax(-1))
        prev = torch.cat([lane.new_zeros((n,1,1)),lane[:,:-1]],dim=1)
        ranking = scores.gather(2,prev.unsqueeze(-1).expand(n,d,1,k)).squeeze(2)
    elif rule=="base":
        ranking = pool.unary
    elif rule=="marginal":
        ranking = marginals(scores.softmax(-1))
    else:
        raise ValueError("Unknown proposal policy")
    # IDs in the pool are sorted. Resolve ties by smaller token ID.
    return ranking.argsort(dim=-1,descending=True,stable=True)[...,:keep].sort(-1).values


def narrow(pool,which,*,preserve):
    """Gather the original edge scores on the retained parent and child indices."""
    n,d,k = pool.tokens.shape
    w = which.size(-1)
    prior = torch.cat([which.new_zeros((n,1,w)),which[:,:-1]],1)
    full = pool.logits.log_softmax(-1) if preserve else pool.logits
    rows = full.gather(2,prior.unsqueeze(-1).expand(n,d,w,k))
    values = rows.gather(3,which.unsqueeze(-2).expand(n,d,w,w))
    return pool.tokens.gather(-1,which),values if preserve else values.log_softmax(-1)


def wide_progress(logp,truth,remaining,nodes=31):
    """Unrestricted best-first control using every candidate at every depth.

    A node matches only if its parent and token both match. The answer only
    labels the selected nodes and never enters the search or the node scores.
    """
    n,d,k = truth.size(0),truth.size(1),logp.size(-1)
    if (not n or d<1 or k<2 or logp.shape!=(n,d,k,k) or remaining.shape!=(n,)
            or not 1<=nodes<=sum(k**(j+1) for j in range(d)) or not torch.isfinite(logp).all()
            or logp.max()>0 or truth.min()< -1 or truth.max()>=k):
        raise ValueError("Invalid reference grid, labels or tree size")
    batch = torch.arange(n,device=logp.device)
    frontier = logp.new_full((n,nodes,k),-torch.inf)
    frontier[:,0] = logp[:,0,0]
    depth = truth.new_zeros(n,nodes+1)
    hit = depth.bool()
    hit[:,0] = True
    for j in range(1,nodes+1):
        value,edge = frontier.flatten(1).max(-1)
        parent,lane = edge//k,edge%k
        index = depth[batch,parent]
        hit[:,j] = hit[batch,parent] & (truth[batch,index]==lane)
        depth[:,j] = index+1
        if j<nodes:
            frontier[batch,parent,lane] = -torch.inf
            more = logp[batch,(index+1).clamp_max(d-1),lane]
            frontier[:,j] = (value[:,None]+more).masked_fill((index+1==d)[:,None],-torch.inf)
    return torch.minimum(hit.sum(-1),remaining)


def progress(logp,truth,remaining,nodes=31):
    if logp.size(-1)==KEEP:
        return progress_on_reference(reference(logp,nodes),truth,remaining)
    return wide_progress(logp,truth,remaining,nodes)
