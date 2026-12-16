"""Replay token selection rules on a common Compact backbone and reference answer."""
from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import torch

from .committed_grid import labels
from .decode import slot_bias
from .extension import visits
from .mtp_tree import propose, shortlist
from .pool_tree import KEEP, POOL, RULES, choose, compact_pool, narrow, progress
from .recovery_value import REPAIRS, boundaries
from .wide import prefix_maps

POLICIES = ("recursive","parallel","wide",
            *(r+suffix for r in RULES for suffix in ("","_mass")))


def prediction(draft,view,token):
    """Compute base scores from earlier states and one confirmed token only."""
    c = draft.model.c
    size = min(c.window,view.size(1))
    rows = view.new_zeros((len(c.taps),c.window,c.target))
    rows[:,:size].copy_(view[:,-size:])
    memory = draft.model.memory(rows.unbind(0))
    return draft.logits(draft.model(memory,token.new_tensor([size]),draft.embed(token)))


def alternatives(head,base,anchor,k=POOL):
    """All deployable policies use the same single-query uncorrected token scores."""
    if base.size(0)!=1 or k<KEEP:
        raise ValueError("Expected a single anchor and at least 16 candidates")
    for key in ("recursive","parallel"):
        grid = propose(head,base,anchor,key)
        yield key,grid.candidates,grid.scores.log_softmax(-1)
    pool = compact_pool(head,base,anchor,k)
    yield "wide",pool.tokens,pool.logits.log_softmax(-1)
    for key in RULES:
        lanes = choose(pool,key)
        for preserve in (False,True):
            yield key+("_mass" if preserve else ""),*narrow(pool,lanes,preserve=preserve)


def missed(events,direct):
    """Classify the first recoverable miss at each visited baseline prefix."""
    greedy = prefix_maps(direct["scores"].argmax(-1)).squeeze(-1).tolist()
    actual = direct["target"].tolist()
    result = {}
    for i in visits([e.step for e in events]):
        e = events[i]
        if e.kind not in REPAIRS:
            continue
        j = e.step-1
        how = "anchor" if j==0 else ("same" if greedy[i][j-1]==actual[i][j-1] else "different")
        result[i] = (j,e.kind,how)
    return result


def oracle_rank(head,base,answer,i,j):
    """Diagnostic only. Supply the known preceding token at one omitted edge."""
    preceding = torch.tensor([answer[i+j]])
    scores = base[:,j]+slot_bias(head,preceding,j)
    return bool((shortlist(scores,KEEP)==answer[i+j+1]).any())


def compare(grids,answer,expected,nodes=31,policies=POLICIES):
    """Check coverage on baseline starts and calls on each policy's own path."""
    n = len(answer)-1
    if not n or len(expected)!=n or list(grids)!=list(policies):
        raise ValueError("Missing variants or anchors")
    left = torch.arange(n,0,-1)
    common = visits(expected)
    result = {}
    for key,(ids,logp) in grids.items():
        if (ids.shape[:2]!=(n,7) or (ids.diff(dim=-1)<=0).any()
                or ids.shape[-1]!=logp.shape[-1] or not torch.isfinite(logp).all()):
            raise ValueError("Invalid policy")
        target = labels(ids,answer)
        advances = progress(logp,target,left,nodes).tolist()
        if key=="recursive" and advances!=expected:
            raise ArithmeticError("The original trajectory changed")
        result[key] = dict(calls=len(visits(advances)),present=int((target>=0).sum()),
            common_gain=sum(advances[i]-expected[i] for i in common),
            longer=sum(advances[i]>expected[i] for i in common),
            shorter=sum(advances[i]<expected[i] for i in common),
            steps=advances)
    return result


@torch.inference_mode()
def study(draft,base,x,answer,direct,calls,k=POOL,*,policies=POLICIES,generate=alternatives):
    n = len(answer)-1
    if (n<1 or x.size(1)!=base+n or x.size(0)!=len(draft.model.c.taps)+1
            or not torch.equal(direct["target"],labels(direct["candidates"],answer))):
        raise ValueError("Changed answer or causal states")
    events = boundaries(SimpleNamespace(table=direct,limits={"original":calls}))
    expected = [e.step for e in events]
    missing = missed(events,direct)
    tables = {key:([],[]) for key in policies}
    counter = Counter()
    for i,token in enumerate(answer[:-1]):
        anchor = torch.tensor([token])
        scores = prediction(draft,x[:-1,:base+i],anchor)
        for key,ids,logp in generate(draft.markov_head,scores,anchor,k):
            tables[key][0].append(ids)
            tables[key][1].append(logp)
        if i in missing:
            j,why,how = missing[i]
            counter[why+"_"+how] += 1
            if why=="absent" and oracle_rank(draft.markov_head,scores,answer,i,j):
                if how!="different":
                    raise ArithmeticError("An unchanged predecessor altered its list")
                counter["oracle_returns"] += 1
    full = {k:(torch.cat(a),torch.cat(b)) for k,(a,b) in tables.items()}
    orig_ids,orig_scores = full["recursive"]
    if (not torch.equal(orig_ids,direct["candidates"]) or
            not torch.equal(orig_scores,direct["scores"].log_softmax(-1))):
        raise ArithmeticError("Recomputed dense reference changed")
    results = compare(full,answer,expected,policies=policies)
    for key,(ids,_) in full.items():
        for i,(j,why,how) in missing.items():
            if why=="absent" and how=="different":
                if (ids[i,j]==answer[i+j+1]).any():
                    counter[key+"_returns"] += 1
                if results[key]["steps"][i]>expected[i]:
                    counter[key+"_gains"] += 1
    return dict(anchors=n,stats=dict(counter),results=results)
