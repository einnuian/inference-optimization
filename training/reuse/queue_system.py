"""Capture every legal four-slot layout and freeze the device profile before evaluation."""
from __future__ import annotations

import time

import torch

from ..candidate_retention import write_json
from .artifacts import digest
from .graphdraft import GraphDraft
from .packet_checks import challenges, products
from .packet_layout import CAPACITY, SWITCH_LAYOUTS, shapes
from .paired_qwen import PairedQwen
from .pilot import append
from .queue_decode import SERIAL, run
from .queue_plan import (CALIBRATION, CONTROLS, EVALUATION, PROBE, PROBE_CAP,
                         header, layout, probe_widths, probes, select, trial_order)
from .rivals import load_rival
from .width_switch import Switch, qualify


def prepare(root, data, net, warm, eos):
    engine = PairedQwen(net,CAPACITY,fixed=True,owners=4,row_limit=128)
    for bank in engine.banks:
        bank.uniform_norm = bank.uniform_silu = True
    for size,tree in SWITCH_LAYOUTS:
        for blocks in shapes(engine,size,tree,switching=True):
            engine.capture(blocks)
        print("VERIFIER", size, tree, len(engine.graphs), flush=True)
    if len(engine.graphs)!=95:
        raise ValueError("Missing verifier layout")
    checks = dict(products=products(engine),groups=challenges(engine,warm,SWITCH_LAYOUTS))
    print("CHECKED", len(checks["products"]), len(checks["groups"]), flush=True)
    parts,rev = load_rival(root,"dspine",net)
    if rev!=data["revision"]:
        raise ValueError("Changed DSpine revision")
    chains = [GraphDraft(parts,"dspine","graph-31",net,CAPACITY) for _ in warm]
    for draft in chains:
        draft.capture()
    drafts = dict(serial=[None]*4,chain=chains,tree=[])
    checks["widths"] = []
    for bank,prompt in zip(engine.banks,warm,strict=True):
        n = prompt.size(1)
        pos = bank.all_pos[None]
        output = bank(prompt,pos[:,:n],bank.make_cache(),True,True,logits_to_keep=1)
        tokens = torch.cat((prompt,output.logits[:,-1].argmax(-1,keepdim=True)),1)
        switch = Switch(parts,net,CAPACITY)
        checks["widths"].append(qualify(switch,tokens,output,pos,n))
        drafts["tree"].append(switch)
    checks["warm"] = warmup(engine,drafts,warm,eos)
    print("WARM",checks["widths"],flush=True)
    return engine,drafts,checks


def warmup(engine,drafts,warm,eos):
    truth = None
    checks = {}
    for name,widths in CONTROLS.items():
        mode = layout(name,widths)
        row = run(engine,warm,drafts[mode],mode,widths,64,eos,audit=True)
        if truth is None:
            truth = row["ids"]
        if row["ids"]!=truth:
            raise ArithmeticError(f"Warmup changed Qwen tokens for {name}")
        checks[name] = digest([truth,row["steps"]])
    return checks


def singles(path,engine,data,prompts,drafts,eos,split,cap):
    rows = []
    with path.open("x") as stream:
        for i in split:
            result = run(engine,[prompts[i]],drafts["serial"],"serial",SERIAL,cap,eos,audit=True)
            row = dict(header(data,dict(indices=[i],method="serial")),**result)
            append(stream,row)
            rows.append(row)
    return rows


def calibrate(dest,engine,data,prompts,drafts,eos):
    torch.cuda.synchronize()
    start = time.monotonic_ns()
    refs = singles(dest/"reference.jsonl",engine,data,prompts,drafts,eos,CALIBRATION,PROBE_CAP)
    rows = []
    with (dest/"probes.jsonl").open("x") as stream:
        for key in probes():
            inputs = [prompts[i] for i in key["indices"]]
            result = run(engine,inputs,drafts["tree"],"tree",probe_widths(key),PROBE_CAP,eos,limit=PROBE)
            row = dict(header(data,key),**result)
            append(stream,row)
            rows.append(row)
    selection = select(data,refs,rows)
    write_json(dest/"selection.json",selection)
    torch.cuda.synchronize()
    end = time.monotonic_ns()
    print("WIDTHS",selection["policies"]["profiled"],digest(selection),flush=True)
    return selection,dict(start_ns=start,end_ns=end,selection=digest(selection))


def evaluate(dest,engine,data,prompts,drafts,eos,selection):
    singles(dest/"single.jsonl",engine,data,prompts,drafts,eos,EVALUATION,data["cap"])
    for audit,file in ((False,"timing.jsonl"),(True,"paths.jsonl")):
        with (dest/file).open("x") as stream:
            for key in trial_order():
                if audit and key["repeat"]:
                    break
                indices,name = key["indices"],key["method"]
                widths = selection["policies"][name]
                mode = layout(name,widths)
                inputs = [prompts[i] for i in indices]
                result = run(engine,inputs,drafts[mode],mode,widths,data["cap"],eos,audit=audit)
                append(stream,dict(header(data,key),**result))
                if (key["order"]+1) % len(selection["policies"])==0:
                    print(file,key["repeat"],indices[0],len(indices),flush=True)
