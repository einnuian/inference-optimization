"""Measure verification calls on frozen development replies after the final update."""
from __future__ import annotations

import time

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import digest, read
from .best import audit, reference
from .committed_grid import labels, one_prefix
from .compact import Compact
from .compact_graph import CapturedCompact
from .decode import decode_head
from .fork import Packed, progress_on_reference
from .mtp_tree import MarkovTree
from .recovery_cache import stage
from .recovery_effect import remaining
from .recovery_loss import ARMS
from .recovery_source import NODES, SLOTS, VALID, capture, roster
from .wide import prefix_maps

MODELS = ("frozen",*ARMS)
SEARCH = ("chain","tree15","tree31")


def advances(candidates,scores,answer,packed=None):
    """Use all single-prefix proposals. Follow each search's own starts later."""
    n = len(answer)-1
    if (candidates.shape!=(n,SLOTS,16) or scores.shape!=(n,SLOTS,16,16)
            or candidates.dtype!=torch.long or n<1 or (candidates.diff(dim=-1)<=0).any()
            or not torch.isfinite(scores).all()):
        raise ValueError("Invalid development grid")
    target = labels(candidates.cpu(),answer)
    left = torch.arange(n,0,-1)
    logp = scores.float().log_softmax(-1).cpu()
    full = reference(logp,NODES) if packed is None else audit(packed,logp)
    narrow = reference(logp,15)
    for key in ("lane","depth","parent","visible"):
        x = getattr(full,key)[:,:15]
        if not torch.equal(x[:,:,:15] if key=="visible" else x,getattr(narrow,key)):
            raise ArithmeticError("Tree searches use different ordering")
    lane = prefix_maps(scores.argmax(-1)).squeeze(-1).cpu()
    chain = torch.minimum(1+(lane==target).long().cumprod(-1).sum(-1),left)
    return dict(chain=chain.tolist(),tree15=progress_on_reference(narrow,target,left).tolist(),
                tree31=progress_on_reference(full,target,left).tolist())


def runner(model,teacher):
    draft = CapturedCompact(model.eval(),teacher,"graph-7")
    draft.refiner = MarkovTree("best",NODES)
    if draft.anchor.is_cuda:
        draft.capture()
    return draft


def captured(draft,history,token):
    size = min(history.size(1),draft.model.c.window)
    for source,dest in zip(history,draft.views,strict=True):
        dest[:size].copy_(source[-size:])
    draft.anchor.copy_(token)
    draft.length.fill_(size)
    draft.graph.replay()
    grid = draft.refiner.grid
    tree = draft.refiner.tree
    return grid,tuple(getattr(tree,key).clone() for key in ("lane","depth","visible","parent"))


@torch.inference_mode()
def measure(draft,base,x,answer):
    n = len(answer)-1
    c = draft.model.c
    if (n<1 or not 1<=base<=c.window or x.shape!=(len(c.taps)+1,base+n,c.target)):
        raise ValueError("Missing validation states")
    anchors = torch.tensor(answer[:-1],device=draft.anchor.device)
    history = x[:-1].to(anchors.device)
    candidates,scores,trees = [],[],[]
    for i in range(n):
        view = history[:,:base+i]
        token = anchors[i:i+1]
        if draft.graph is None:
            grid = one_prefix(draft,view,token)
        else:
            grid,tree = captured(draft,view,token)
            trees.append(tree)
        if i in (0,n-1):
            # Compute the dense greedy chain independently at both endpoints.
            length = min(view.size(1),c.window)
            aligned = view.new_zeros((len(c.taps),c.window,c.target))
            aligned[:,:length].copy_(view[:,-length:])
            mem = draft.model.memory(aligned.unbind(0))
            code = draft.model(mem,token.new_tensor([length]),draft.embed(token))
            if not torch.equal(grid.chain(),decode_head(draft,draft.logits(code),token)):
                raise ArithmeticError("Chain differs from dense greedy decoding")
            if trees:
                fresh = one_prefix(draft,view,token)
                if (not torch.equal(fresh.candidates,grid.candidates)
                        or not torch.equal(fresh.scores,grid.scores)):
                    raise ArithmeticError("Graph differs from a direct prefix")
        candidates.append(grid.candidates.clone())
        scores.append(grid.scores.clone())
    packed = Packed(*(torch.cat(v) for v in zip(*trees,strict=True))) if trees else None
    return advances(torch.cat(candidates),torch.cat(scores),answer,packed)


def trained(out,receipt,key):
    path = out/(key+".pt")
    if sha_file(path)!=receipt["files"][key]:
        raise ValueError("Changed trained weights")
    payload = torch.load(path,map_location="cpu",weights_only=True)
    if (payload["arm"]!=key or digest(payload["signature"])!=digest(receipt["signature"])
            or payload["step"]!=64):
        raise ValueError("Unregistered point or model")
    model = Compact()
    model.load_state_dict(payload["model"],strict=True)
    return model


@torch.inference_mode()
def validation(args,teacher,parent):
    """Read the validation cache only after all four final model files are closed."""
    start = time.monotonic()
    out = args.out
    receipt = read(out/"complete.json")
    if len(receipt["log"])!=64 or set(receipt["files"])!=set(ARMS):
        raise ValueError("Finish all four training runs before validation")
    refs,_ = roster(args.states,"validation")
    states = stage(args.cache/"validation.zip",refs,args.scratch/"validation")
    device = teacher.head.weight.device
    data = [(i,capture(states,ref)) for i,ref in refs.items()]
    rows = []
    for key in MODELS:
        model = parent if key=="frozen" else trained(out,receipt,key)
        draft = runner(model.to(device=device,dtype=torch.bfloat16),teacher)
        totals = dict.fromkeys(SEARCH,0)
        for j,(i,case) in enumerate(data,1):
            moves = measure(draft,*case)
            for name,steps in moves.items():
                totals[name] += remaining(steps)[0]
            rows.append(dict(i=i,source=refs[i][0]["sha"],model=key,steps=moves))
            if j%16==0:
                print("VALIDATE",key,j,totals,time.monotonic()-start,flush=True)
        del draft,model
    if len(rows)!=VALID*len(MODELS):
        raise ArithmeticError("Missing validation output")
    write_json(out/"development.json",dict(training=sha_file(out/"complete.json"),
        elapsed=time.monotonic()-start,rows=rows,signature=digest(rows)))
    print("DEVELOPMENT",digest(rows),sha_file(out/"development.json"),flush=True)
