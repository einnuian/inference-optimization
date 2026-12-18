"""Verify one completed continuation study and export only aggregate comparisons."""
from __future__ import annotations

import argparse
import csv
from itertools import combinations
import math
import os
from pathlib import Path

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import GPUS, digest, read
from .paired import export
from .recovery_diagnostics import concentration
from .recovery_effect import remaining
from .recovery_loss import ARMS
from .recovery_source import SLOTS, TRAIN, VALID, roster
from .recovery_summary import DRAWS, SEED, analyze
from .recovery_train import STEPS, audit, design, schedule
from .recovery_validation import trained

TRAINING = "2e70921ee02b6e47c1801e340945f39fb645c00e"
PATHS = "84bed01de97f2c41076bffbf773f49b284ac14b8594bbd8af4f9d1c21ea77ac2"


def compare_reference(rows,path,gpu):
    """Count numerical departures from the original, single-prefix CPU grid."""
    if sha_file(path)!=PATHS:
        raise ValueError("Wrong comparison trajectories")
    base = {r["i"]:r for r in rows if r["model"]=="frozen"}
    if sorted(base)!=list(range(TRAIN,TRAIN+VALID)):
        raise ValueError("Incomplete frozen comparator")
    result = []
    with path.open() as stream:
        reference = list(csv.DictReader(stream))
    for nodes in (15,31):
        known = [r for r in reference if r["split"]=="validation" and int(r["nodes"])==nodes]
        differences = mismatches = current = original = anchors = 0
        for (i,row),r in zip(sorted(base.items()),known,strict=True):
            if int(r["case"])!=i or r["model"]!="compact" or int(r["horizon"])!=128:
                raise ValueError("Different validation answers")
            expected = list(map(int,r["steps"].split()))
            actual = row["steps"][f"tree{nodes}"]
            differences += sum(x!=y for x,y in zip(expected,actual,strict=True))
            mismatches += int(expected!=actual)
            current += remaining(actual)[0]
            original += remaining(expected)[0]
            anchors += len(expected)
        if anchors!=15495 or original!={15:5820,31:5471}[nodes]:
            raise ArithmeticError("Reference trajectory changed")
        if gpu=="cpu" and differences:
            raise ArithmeticError("A frozen proposal changed its advance on CPU")
        result.append(dict(nodes=nodes,device=gpu,starts=anchors,changed=differences,
                           replies_changed=mismatches,prior_calls=original,current_calls=current))
    return result


def diagnostics(history,stats):
    if len(stats)!=TRAIN or [x["i"] for x in stats]!=list(range(TRAIN)):
        raise ValueError("Missing weight diagnostics")
    concentration_rows,directions = [],[]
    for key in ARMS:
        def mean(field):
            return math.fsum(row["weights"][key][field] for row in stats)/len(stats)
        norms = [r["norms"][key] for r in history]
        clip = [r["clip"][key] for r in history]
        if any(c!=min(1.,1./(n+1e-6)) or n<0 for c,n in zip(clip,norms,strict=True)):
            raise ValueError("Incorrect gradient scale")
        concentration_rows.append(dict(model=key,updates=len(history),max_weight_mean=mean("maximum"),
            effective_mean=mean("effective"),mean_norm=math.fsum(norms)/len(history),
            clipped=sum(c<1 for c in clip),mean_clip=math.fsum(clip)/len(history)))
    for row in history:
        if row["step"] not in (1,32,64):
            continue
        for k in ("gradient","change"):
            rec = row[k]
            for a,b in combinations(ARMS,2):
                cosine = rec["cosine"][a+"_"+b]
                x,y = rec["norm"][a],rec["norm"][b]
                if not (0<x<math.inf and 0<y<math.inf and cosine is not None and abs(cosine)<=1.00001):
                    raise ValueError("Nonfinite or missing direction")
                directions.append(dict(step=row["step"],quantity=k,first=a,second=b,norm1=x,norm2=y,
                                       cosine=cosine))
    return dict(concentration=concentration_rows,directions=directions)


def registered(run):
    receipt = read(run/"complete.json")
    spec = receipt["signature"]
    allocation = receipt["allocation"]
    gpu = spec["gpu"]
    hardware = allocation["hardware"]
    job = allocation["job"]
    if (run.parent.name!=TRAINING or not run.name.startswith(f"{gpu}-{job}-")
            or not job.isdigit() or not run.name.split("-")[-1].isdigit()
            or read(run/"start.json")!=dict(signature=spec,allocation=allocation)):
        raise ValueError("Wrong training run")
    if gpu=="cpu":
        if allocation["threads"]!=16 or hardware["cpu"]!="AVX512":
            raise ValueError("Different CPU comparison")
    elif (gpu not in GPUS or hardware["gpu"]!=GPUS[gpu] or hardware["slurm"]!=job
            or hardware["release"]!=TRAINING or not hardware["uuid"]):
        raise ValueError("Different physical training device")
    signature,order = design(TRAINING,gpu)
    if (digest(signature)!=digest(spec) or set(receipt["files"])!=set(ARMS)
            or len(receipt["log"])!=STEPS or not 0<=receipt["start_step"]<STEPS
            or (allocation["prior"] is None)!=(receipt["start_step"]==0)
            or any(r["job"]!=job for r in receipt["log"][receipt["start_step"]:])):
        raise ValueError("Wrong study signature or progress")
    return receipt,order


def run(args):
    receipt,order = registered(args.run)
    gpu = receipt["signature"]["gpu"]
    refs,_ = roster(args.states,"train")
    rows = schedule(args.schedule,refs)
    audit(receipt["log"],order,rows)
    stats = read(args.run/"concentration.json")
    if (sha_file(args.run/"concentration.json")!=receipt["concentration"]
            or digest(stats)!=digest(concentration(rows,SLOTS))):
        raise ValueError("Different gradient weights")
    for key in ARMS:
        model = trained(args.run,receipt,key)
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Nonfinite weights")
        del model
    dev = read(args.run/"development.json")
    if dev["training"]!=sha_file(args.run/"complete.json") or digest(dev["rows"])!=dev["signature"]:
        raise ValueError("Unmatched development or checkpoint receipt")
    validation,_ = roster(args.states,"validation")
    tables = analyze(dev["rows"],validation)
    tables.update(diagnostics(receipt["log"],stats))
    tables["reference"] = compare_reference(dev["rows"],args.paths,gpu)
    args.out.mkdir(parents=True,exist_ok=False)
    files = {}
    for key,items in tables.items():
        path = args.out/(key+".csv")
        path.write_text(export(items))
        files[key] = dict(sha256=sha_file(path),count=len(items))
    write_json(args.out/"complete.json",dict(release=os.environ["REUSE_COMMIT"],job=os.environ["SLURM_JOB_ID"],
        training_job=receipt["allocation"]["job"],training_release=TRAINING,gpu=gpu,baseline=PATHS,
        training=dev["training"],development=sha_file(args.run/"development.json"),
        teacher_changes=sum(x["teacher_changes"] for x in receipt["log"]),
        draws=DRAWS,seed=SEED,files=files))
    print("PRIMARY",next(x for x in tables["comparisons"] if x["primary"]),flush=True)
    print("VERIFIED",files,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for k in ("run","states","schedule","paths","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    run(parser.parse_args())
