"""Compare the original and grouped full-vocabulary Compact heads on development data."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import time

import torch

from ..candidate_retention import sha_file, write_json
from . import compact_group_checks, golem_study
from .artifacts import GPUS, TARGET, device_info, digest, read, source
from .compact import Config
from .compact_group import CompactOwner, GroupedCompact
from .compact_group_records import BASE, GROUPED, METHODS, SERIAL, score
from .diagnostic import read_compact
from .golem_joint import DEVICES, PROFILE
from .math_panel import CAP
from .native_panel import finish, requests
from .packet_joint import relocate, unpack
from .packet_layout import CAPACITY
from .packet_system import COMPACT
from .verified_arms import FIXED, location

PROGRAM = "compact-grouped-head-v1"


def checkpoint(args):
    """Bind the actual fixed weights to the matched training record and both references."""
    path, name, expected = location(args, COMPACT)
    receipt = read(args.match/"trained.json")
    if (expected != FIXED[4608] or name != "prefix-4608" or sha_file(path) != expected
            or set(receipt["signature"]["matched_round1"]["references"]) != {"dspark", "dflash"}):
        raise ValueError("Use the original matched Compact checkpoint at step 4608")
    actual, model, sha = read_compact(path, receipt=receipt)
    if (actual, sha) != (name, expected) or model.c != Config():
        raise ValueError("Changed Compact weights, architecture or update")
    return model, dict(model=COMPACT, sha256=sha, training=digest(receipt))


def register(args, weights):
    if args.count not in (4, 24) or args.gpu not in DEVICES:
        raise ValueError("Choose a development panel and a supported GPU")
    data = requests(args.root, args.study, args.count, PROFILE, mirrored=True)
    indices = range(4) if args.count == 4 else range(8, 32)
    prompts = data["inputs"]+data["warm"]
    if (data["labels"] != list(map(str, indices)) or data["count"] != args.count
            or data["cap"] != CAP or data["mirrored"] is not True or data["profile"] != PROFILE
            or len(data["inputs"]) != args.count or len(data["warm"]) != 2
            or len({tuple(row) for row in prompts}) != args.count+2
            or max(max(map(len, prompts)), sum(map(len, data["warm"]))) + CAP + 63 > CAPACITY
            or not data["eos"] or not all(prompts)
            or any(type(t) is not int or not 0 <= t < Config.vocab for row in [*prompts, data["eos"]] for t in row)):
        raise ValueError("Changed development prompts, token IDs or stopping conditions")
    data.update(program=PROGRAM, weights=weights, methods=list(METHODS),
                layouts={k: list(v) for k, v in METHODS.items()})
    return data


def validate_checks(checks):
    golem_study.validate_verifier(checks)
    compact_group_checks.validate(checks["draft"])
    warm = checks["warm"]
    if (set(warm) != set(METHODS) or len({w["ids"] for w in warm.values()}) != 1
            or any(not re.fullmatch("[a-f0-9]{64}", w[k]) for w in warm.values() for k in ("ids", "single", "batch"))
            or warm[BASE]["single"] != warm[GROUPED]["single"]
            or any(warm[m]["single"] != warm[m]["batch"] for m in (SERIAL, BASE))):
        raise ValueError("Changed warmup paths or visible tokens")


def prepare(data, model, warm):
    engine, checks = golem_study.prepare_verifier(data, warm)
    if len(engine.graphs) != 30:
        raise ValueError("Capture both verifier layouts for all 15 active subsets")
    model = model.cuda()
    states = [CompactOwner(model, bank) for bank in engine.banks]
    group = GroupedCompact(states)
    for state in states:
        state.capture()
    group.capture()
    drafts = {SERIAL: [None]*4, BASE: states, GROUPED: states}
    checks["draft"] = compact_group_checks.qualify(engine, group, warm)
    checks["warm"] = golem_study.warmup(engine, drafts, warm, set(data["eos"]), group,
                                        methods=METHODS, grouped_method=GROUPED)
    validate_checks(checks)
    print("QUALIFIED", digest(checks), flush=True)
    return engine, drafts, group, checks


@torch.inference_mode()
def run(args, data, model):
    source(args.root)
    info = device_info(args.gpu)
    info.update(method=PROGRAM, requests=digest(data), begin_ns=time.monotonic_ns())
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out/"requests.json", data)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    warm = [torch.tensor([x], device="cuda") for x in data["warm"]]
    warm += [torch.cat([a, b], 1) for a, b in (warm, warm[::-1])]
    prompts = [torch.tensor([x], device="cuda") for x in data["inputs"]]
    engine, drafts, group, checks = prepare(data, model, warm)
    info.update(setup_peak=torch.cuda.max_memory_allocated())
    torch.cuda.reset_peak_memory_stats()
    golem_study.evaluate(args.out, engine, data, prompts, drafts, set(data["eos"]), group,
                         methods=METHODS, grouped_method=GROUPED)
    info.update(evaluation_peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
    checks["results"] = score(args, data, golem_study.read_rows(args.out/"timing.jsonl"))
    finish(args.out, info, checks)


def verify(args, data, *, pilot=False):
    original = read(args.out/"requests.json")
    info, rows, checks = unpack(args.out, digest(original))
    if (digest(relocate(data, original["paths"]["target"])) != digest(original)
            or info["release"] != args.out.parent.name or info["target"] != TARGET
            or info["gpu"] != GPUS[args.gpu] or info["method"] != PROGRAM
            or not all(info[k] for k in ("uuid", "slurm", "host", "driver", "torch", "cuda", "transformers"))
            or not 0 < info["begin_ns"] < info["end_ns"]
            or not 0 < info["evaluation_peak"] <= info["reserved"] <= info["memory"]
            or not 0 < info["setup_peak"] <= info["memory"]):
        raise ValueError("Changed experiment, device, release or checkpoint")
    validate_checks(checks)
    result = score(args, data, rows)
    if digest(result) != digest(checks["results"]):
        raise ArithmeticError("Reconstructed results differ from the measurement")
    print("PILOT_VERIFIED" if pilot else "VERIFIED", info["slurm"], args.count,
          result["comparisons"], flush=True)


def verify_pilot(args, weights):
    receipt = args.pilot/"complete.json"
    checksum = sha_file(receipt)
    identity = read(receipt)["identity"]
    gpu = next((name for name in DEVICES if GPUS[name] == identity["gpu"]), None)
    if gpu is None or identity["release"] != args.out.parent.name:
        raise ValueError("Use an A6000, L40 or L40S pilot from the same release")
    pilot = argparse.Namespace(root=args.root, study=args.study, out=args.pilot, gpu=gpu, count=4)
    verify(pilot, register(pilot, weights), pilot=True)
    if sha_file(receipt) != checksum:
        raise ValueError("Pilot changed during verification")
    return checksum


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("action", choices=("measure", "verify"))
    for name in ("root", "study", "match", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--gpu", choices=DEVICES, required=True)
    parser.add_argument("--count", type=int, choices=(4, 24), required=True)
    parser.add_argument("--pilot", type=Path)
    args = parser.parse_args(argv)
    if (args.count == 24) != (args.pilot is not None):
        parser.error("Supply --pilot only for the 24-question run.")
    release = args.out.parent.name
    if (not re.fullmatch("[a-f0-9]{40}", release)
            or args.action == "measure" and os.environ.get("REUSE_COMMIT") != release):
        parser.error("Place each run under the active release commit.")
    model, weights = checkpoint(args)
    pilot_hash = verify_pilot(args, weights) if args.pilot is not None else None
    data = register(args, weights)
    if pilot_hash:
        data["pilot_sha256"] = pilot_hash
    if args.action == "measure":
        run(args, data, model)
    verify(args, data)


if __name__ == "__main__":
    main()
