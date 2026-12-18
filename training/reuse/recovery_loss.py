"""Reweight a fixed set of Compact training examples by the cost of a missed edge."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from .recovery_value import REPAIRS, repair
from .supervision import weights

ARMS = ("prefix", "immediate", "future", "rotated")
RATE = .25
MIX = .5


def assign(events,slots):
    """Give immediate and future weighting the same repair and reach model.

    The placebo permutes the future weights only within the same reply, slot,
    reachability support and type of miss. The terminal token has no successor.
    """
    if type(slots) is not int or slots<1 or not events:
        raise ValueError("Supply at least one supervised anchor and a positive width")
    result = repair(events,RATE)
    rows = defaultdict(list)
    early = torch.zeros(len(events),slots,dtype=torch.float64)
    benefit = torch.zeros_like(early)
    for i,e in enumerate(events):
        if (e.step>slots+1 or e.kind in REPAIRS and e.step>slots
                or e.kind=="depth" and e.step!=slots+1):
            raise ValueError("Recovery changes the original model horizon")
        if e.kind not in REPAIRS or result.reach[i]==0:
            continue
        j = e.step-1
        rows[e.kind,j].append(i)
        early[i,j] = result.reach[i]
        benefit[i,j] = max(0.,result.benefit[i])
    rotated = benefit.clone()
    for (_,j),indices in rows.items():
        rotated[indices,j] = benefit[indices,j].roll(len(indices)//2)
    valid = torch.arange(len(events))[:,None]+torch.arange(slots)[None,:]<len(events)
    # A greedy trajectory is consistent with itself even if a different matrix
    # product rounds a teacher logit to a tie. Always keep the stored hard labels.
    clean = torch.zeros_like(valid,dtype=torch.long)
    base = weights(clean,clean,valid,"prefix").double()
    base /= base.sum()
    plan = {"prefix":base}
    fallback = not bool(benefit.sum())
    for key,t in zip(ARMS[1:],(early,benefit,rotated),strict=True):
        if (t[~valid]!=0).any() or not torch.isfinite(t).all():
            raise ArithmeticError("A training weight touched padding")
        plan[key] = base if fallback else (1-MIX)*base+MIX*t/t.sum()
    if any(not math.isclose(float(w.sum()),1.,abs_tol=1e-12) or w.min()<0 for w in plan.values()):
        raise ArithmeticError("Unbalanced training examples")
    stat = dict(fallback=int(fallback),anchors=len(events),windows=int(valid.sum()),
                changed=int((rotated!=benefit).sum()),positive=int((benefit>0).sum()),
                negative=sum(x<0 for x in result.benefit),
                rotation_tv=float((plan["future"]-plan["rotated"]).abs().sum()/2),
                immediate_tv=float((plan["future"]-plan["immediate"]).abs().sum()/2))
    return {key:w.float() for key,w in plan.items()},stat


@dataclass
class Frame:
    anchors: torch.Tensor
    history: list
    input_embedding: torch.Tensor
    target: torch.Tensor
    hidden: torch.Tensor
    teacher: torch.Tensor
    index: torch.Tensor
    distribution: dict
    changes: int


@torch.no_grad()
def prepare(readout,model,base,features,answer,plan):
    """At answer token i use states strictly before i to predict i+1 through i+7."""
    n = len(answer)-1
    c = model.c
    device = readout.head.weight.device
    if (not 1<=base<=c.window or n<1 or features.shape!=(len(c.taps)+1,base+n,c.target)
            or set(plan)!=set(ARMS) or any(w.shape!=(n,c.slots) for w in plan.values())
            or any(p.requires_grad for m in (readout.head,readout.embed) for p in m.parameters())):
        raise ValueError("Mismatched labels, packed Qwen states or frozen readout")
    ids = torch.tensor(answer,dtype=torch.long,device=device)
    features = features.to(device)
    inputs = readout.embed(ids[:-1])
    anchors = torch.arange(n,device=device)
    grid = anchors[:,None]+torch.arange(c.slots,device=device)
    valid = grid<n
    distribution = {key:w.to(device) for key,w in plan.items()}
    if any((w[~valid]!=0).any() or not torch.isfinite(w).all() or w.min()<0
           or not torch.isclose(w.sum(),w.new_tensor(1.)) for w in distribution.values()):
        raise ValueError("Mismatched loss support or total mass")
    history = list(features[:-1,:base+n-1].unbind(0))
    hidden = features[-1,base:]
    logits = readout.head(hidden)
    changed = int((logits.argmax(-1)!=ids[1:]).sum())
    # Keep one target distribution per distinct token and share it across arms.
    return Frame(anchors+base,history,inputs,ids[1:],hidden,logits,grid.clamp_max(n-1),
                 distribution,changed)


def score(prediction,draft,hidden,teacher,labels):
    """Use the same distillation, hard prediction and feature terms in every arm."""
    lp = F.log_softmax(teacher.float(),dim=-1)
    logq = F.log_softmax(draft.float(),dim=-1)
    kl = (lp.exp()*(lp-logq)).sum(-1)
    hard = -logq.gather(-1,labels.unsqueeze(-1)).squeeze(-1)
    distance = 1-F.cosine_similarity(prediction.float(),hidden.float(),dim=-1)
    return .75*kl+.25*hard+.25*distance


def backward(student,readout,frame,arm,batch,chunk):
    """Chunk the vocabulary products while preserving one unit of loss per reply."""
    if arm not in ARMS or min(batch,chunk)<1 or readout.head.weight.requires_grad:
        raise ValueError("Invalid training control or readout")
    dev = frame.teacher.device.type
    def mixed():
        return torch.autocast(dev,dtype=torch.bfloat16,enabled=frame.teacher.dtype==torch.bfloat16)
    with mixed():
        prediction = student(student.memory(frame.history),frame.anchors,frame.input_embedding)
    grad = torch.empty_like(prediction)
    losses = []
    for i in range(0,len(prediction),chunk):
        s = slice(i,i+chunk)
        index = frame.index[s]
        pred = prediction[s].detach().requires_grad_(True)
        with mixed():
            draft = readout.head(pred)+student.correction_for(frame.input_embedding[index],pred)
        costs = score(pred,draft,frame.hidden[index],frame.teacher[index],frame.target[index])
        loss = (costs*frame.distribution[arm][s]).sum()
        (loss/batch).backward()
        losses.append(loss.detach())
        grad[s] = pred.grad
        del draft,pred,costs,loss
    prediction.backward(grad)
    return torch.stack(losses).sum()
