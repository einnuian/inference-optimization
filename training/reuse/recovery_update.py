"""Run one matched Compact optimizer update over the same replies in all four arms."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import math
from pathlib import Path
import shutil
import time

import torch

from ..candidate_retention import sha_file
from ..native_export_contract import TARGET
from .artifacts import read
from .committed_grid import FrozenReadout
from .compact import Compact, Config
from .recovery_diagnostics import after, before
from .recovery_loss import ARMS, assign, backward, prepare
from .recovery_source import MATCH, SLOTS
from .recovery_value import Event
from .train import DATA_SHA
from .verified_arms import FIXED, location

RECEIPT = "967d90e85013d7c6a4672c59fdc27336cd0ddc11d7003e8a92199c3a313ca96d"
BATCH = 8
CHUNK = 16
LR = 4e-5
STEPS = 64


def readout(root,scratch,device):
    """Verify only the Qwen files used by this experiment, on private local disk."""
    receipt = root/"teacher-snapshot.json"
    if sha_file(receipt)!=RECEIPT:
        raise ValueError("Unexpected teacher receipt")
    record = read(receipt)
    path = Path(record["path"])
    if path.name!=TARGET or record["revision"]!=TARGET or record["model_id"]!="Qwen/Qwen3-8B":
        raise ValueError("Unexpected teacher")
    scratch.mkdir(mode=0o700,exist_ok=False)
    def stage(name):
        if Path(name).name!=name or name not in record["verified_sha256"]:
            raise ValueError("Unregistered teacher asset")
        dest = scratch/name
        with (path/name).open("rb") as src,dest.open("xb") as f:
            shutil.copyfileobj(src,f,4*1024**2)
        if sha_file(dest)!=record["verified_sha256"][name]:
            raise ValueError("Teacher matrix file changed")
        return dest
    mapping = read(stage("model.safetensors.index.json"))["weight_map"]
    for name in sorted({mapping[k] for k in ("lm_head.weight","model.embed_tokens.weight")}):
        stage(name)
    teacher = FrozenReadout(scratch)
    teacher.embed.to(device)
    teacher.head.to(device)
    return teacher


def initial(args):
    if sha_file(args.match/"trained.json")!=MATCH:
        raise ValueError("Unregistered fixed checkpoint")
    path,name,expected = location(args,"matched-4608")
    if name!="prefix-4608" or sha_file(path)!=FIXED[4608] or expected!=FIXED[4608]:
        raise ValueError("Different input weights")
    payload = torch.load(path,map_location="cpu",weights_only=True)
    sig,state = payload["signature"],payload["model"]
    if (sig["model"]!=asdict(Config()) or sig["mode"]!="prefix" or sig["teacher"]!=TARGET
            or sig["data"]!=DATA_SHA or payload["best"]["step"]!=4608
            or any(t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in state.values())):
        raise ValueError("Expected the fixed FP32 model at update 4608")
    model = Compact()
    model.load_state_dict(state,strict=True)
    return model


def students(parent,device):
    arms = {k:deepcopy(parent).to(device).train() for k in ARMS}
    optim = {k:torch.optim.AdamW(net.parameters(),lr=LR,betas=(.9,.95),weight_decay=.01,
                               fused=torch.device(device).type=="cuda") for k,net in arms.items()}
    return arms,optim


def packet(teacher,model,source,record):
    base,x,answer = source
    events = [Event(*pair) for pair in record["events"]]
    plan,stats = assign(events,SLOTS)
    if len(events)!=len(answer)-1 or stats!=record["stats"]:
        raise ValueError("Changed correction weights")
    return prepare(teacher,model,base,x,answer,plan)


def update(arms,optim,teacher,frames,*,measure=False):
    """Each network has separate parameters, gradients and optimizer state."""
    if tuple(arms)!=ARMS or tuple(optim)!=ARMS:
        raise ValueError("Incomplete study")
    start = time.monotonic()
    for opt in optim.values():
        opt.zero_grad(set_to_none=True)
    losses = {key:[] for key in ARMS}
    changed = anchors = 0
    for i,frame in enumerate(frames):
        if i>=BATCH:
            raise ValueError("Too many replies")
        anchors += len(frame.anchors)
        changed += frame.changes
        for key,net in arms.items():
            losses[key].append(backward(net,teacher,frame,key,BATCH,CHUNK))
    if len(losses["prefix"])!=BATCH:
        raise ValueError("Incomplete update")
    means = {k:float(torch.stack(items).mean()) for k,items in losses.items()}
    if any(not math.isfinite(v) for v in means.values()):
        raise FloatingPointError("Nonfinite loss")
    norms = {}
    for key,net in arms.items():
        if any(p.grad is None for p in net.parameters()):
            raise RuntimeError("A parameter received no gradient")
        norms[key] = float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
    extra = dict(clip={k:min(1.,1./(norm+1e-6)) for k,norm in norms.items()})
    if measure:
        extra["gradient"],saved = before(arms)
    for opt in optim.values():
        opt.step()
    if measure:
        extra["change"] = after(arms,saved)
    if teacher.head.weight.is_cuda:
        torch.cuda.synchronize()
    return dict(losses=means,norms=norms,anchors=anchors,teacher_changes=changed,
                wall_seconds=time.monotonic()-start,**extra)
