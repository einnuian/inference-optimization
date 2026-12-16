"""Profile and evaluate DSpine tree widths on the same physical device."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import GPUS, TARGET, device_info, digest, read, source, target_model
from .math_panel import grade, verified
from .native_panel import finish
from .packet_checks import PRODUCTS, validate
from .packet_joint import relocate
from .packet_layout import SWITCH_LAYOUTS
from .queue_arrivals import analyze
from .queue_plan import CONTROLS, EVALUATION, probes, register, select, trial_order
from .queue_results import compare, reconcile
from .queue_system import calibrate, evaluate, prepare
from .width_switch import WIDTHS

FILES = ("reference.jsonl","probes.jsonl","selection.json","single.jsonl","paths.jsonl","device.json")


def clocks(info,selection):
    c = info["calibration"]
    seconds = (c["end_ns"]-c["start_ns"])*1e-9
    if (c["selection"]!=digest(selection) or
            not info["begin_ns"]<=c["start_ns"]<c["end_ns"]<=info["trial_ns"]<info["trial_end_ns"]
            or seconds<selection["reference_seconds"]+selection["probe_seconds"]):
        raise ValueError("Invalid calibration interval or selection")
    return seconds


def validate_warmup(checks):
    validate(checks["groups"],SWITCH_LAYOUTS)
    actual = [(name,n) for name,n,*_ in checks["products"]]
    if (actual!=[(k,n) for k in PRODUCTS for n in (65,96,128)]
            or checks["widths"]!=[list(WIDTHS)]*4 or set(checks["warm"])!=set(CONTROLS)):
        raise ValueError("Incomplete check of row products, proposal widths or warmup")


def records(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def score(args,data,info):
    from transformers import AutoTokenizer
    dest = args.out
    selection = read(dest/"selection.json")
    checked = select(data,list(records(dest/"reference.jsonl")),records(dest/"probes.jsonl"))
    if selection!=checked:
        raise ArithmeticError("Device profile differs from raw calibration")
    duration = clocks(info,checked)
    timings = list(records(dest/"timing.jsonl"))
    truth = reconcile(data,checked["policies"],records(dest/"single.jsonl"),
                      timings,records(dest/"paths.jsonl"))
    tokenizer = AutoTokenizer.from_pretrained(data["paths"]["target"],local_files_only=True,
                                              trust_remote_code=False)
    items = verified(args.root,tokenizer,args.study)
    if [x.ids for x in items]!=data["inputs"]:
        raise ArithmeticError("Changed grading keys")
    grades = [grade(tokenizer,ids,data["eos"],items[i].gold,data["cap"])
              for i,ids in zip(EVALUATION,truth,strict=True)]
    return dict(files={name:sha_file(dest/name) for name in FILES},grades=grades,
                truth=digest(truth),calibration_seconds=duration,
                results=compare(timings,checked,grades,duration))


def verify(args,data):
    dest = args.out
    requests = read(dest/"requests.json")
    receipt = read(dest/"complete.json")
    checks = read(dest/"checks.json")
    info = receipt["identity"]
    device = read(dest/"device.json")
    if (requests!=relocate(data,requests["paths"]["target"]) or info["requests"]!=digest(requests)
            or info["method"]!=data["profile"] or info["gpu"]!=GPUS[args.gpu]
            or info["release"]!=dest.parent.name or info["target"]!=TARGET
            or info["end_ns"]<info["trial_end_ns"] or any(info[k]!=v for k,v in device.items())
            or receipt["checks"]!=sha_file(dest/"checks.json")
            or receipt["sha256"]!=sha_file(dest/"timing.jsonl")):
        raise ValueError("Changed requests, device or timing evidence")
    validate_warmup(checks)
    result = score(args,data,info)
    if any(digest(checks[k])!=digest(v) for k,v in result.items()):
        raise ArithmeticError("Changed selection, grading or result")
    print("VERIFIED",info["slurm"],digest(result),flush=True)
    return receipt["sha256"]


@torch.inference_mode()
def measure(args,data):
    source(args.root)
    info = device_info(args.gpu)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    dest = args.out
    dest.mkdir(parents=True,exist_ok=False)
    write_json(dest/"requests.json",data)
    info.update(method=data["profile"],requests=digest(data),begin_ns=time.monotonic_ns())
    write_json(dest/"device.json",info)
    def tensors(rows):
        return [torch.tensor([x],dtype=torch.long,device="cuda") for x in rows]
    warm,prompts = tensors(data["warm"]),tensors(data["inputs"])
    eos = set(data["eos"])
    warm += [torch.cat([a,b],1) for a,b in (warm,warm[::-1])]
    net = target_model(data["paths"]["target"],disable_mmap=True)
    engine,drafts,checks = prepare(args.root,data,net,warm,eos)
    validate_warmup(checks)
    info.update(setup_peak=torch.cuda.max_memory_allocated())
    torch.cuda.reset_peak_memory_stats()
    selected,clock = calibrate(dest,engine,data,prompts,drafts,eos)
    info.update(calibration=clock,trial_ns=time.monotonic_ns())
    evaluate(dest,engine,data,prompts,drafts,eos,selected)
    info.update(trial_end_ns=time.monotonic_ns(),peak=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved())
    checks.update(score(args,data,info))
    finish(dest,info,checks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("prepare","measure","verify","arrivals"))
    parser.add_argument("--gpu",choices=GPUS)
    parser.add_argument("--out",type=Path)
    for name in ("root","study"):
        parser.add_argument("--"+name,required=True,type=Path)
    args = parser.parse_args()
    data = register(args.root,args.study)
    print("REGISTERED",digest(data),data["calibration"],data["evaluation"],
          len(list(probes())),len(list(trial_order())),flush=True)
    if args.mode=="prepare":
        return
    if not args.gpu or not args.out:
        parser.error("Supply the GPU and run directory")
    if args.mode=="measure":
        measure(args,data)
    expected = verify(args,data)
    if args.mode=="arrivals":
        path = args.out/"timing.jsonl"
        report = analyze(records(path))
        if sha_file(path)!=expected:
            raise ValueError("Timing evidence changed after verification")
        print("ARRIVALS",json.dumps(dict(timing_sha256=expected,results=report),allow_nan=False))


if __name__=="__main__":
    main()
