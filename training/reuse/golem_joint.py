"""Compare the two Golem implementations with serial Qwen and optional SGLang runs."""
from __future__ import annotations

import argparse
from pathlib import Path
import re

from ..candidate_retention import sha_file, write_json
from .artifacts import GPUS, TARGET, digest, read
from .group_native import run as native
from .math_panel import grade, verified
from .native_engine import sgl_options
from .native_panel import PLUGIN, engines, question_block, requests, schedule
from .packet_cost import contrasts, grouped, summarize, validate_native

PROFILE = "dspine-depth"
NATIVE = engines(PROFILE)
DEVICES = ("A6000", "L40", "L40S")


def order(data):
    if data["native"] == NATIVE:
        return schedule(PROFILE)
    if data["native"] == []:
        return [("controlled", None)]
    raise ValueError("Unexpected native engines")


def sequence_file(data):
    return "".join(f"{name}\t{phase if phase is not None else '-'}\n" for name, phase in order(data))


def design(args, count, controlled_only):
    from .golem_study import METHODS
    program = "golem-batch-v1"
    if getattr(args, "wide", False) and not getattr(args, "cross", False):
        raise ValueError("The wide comparison requires a crossed experiment")
    if getattr(args, "cross", False):
        from .golem_cross import METHODS, PROGRAM
        if controlled_only != (count == 4):
            raise ValueError("Select a four-question control pilot or a 24-question native comparison")
        program = PROGRAM
        if getattr(args, "wide", False):
            from .golem_cross import ALL as METHODS, FULL as program
            if controlled_only or count != 24:
                raise ValueError("Use the full six-way study with 24 questions and both native engines")
    if count not in (4, 24) or args.gpu not in DEVICES:
        raise ValueError("Select four or 24 development questions on A6000, L40 or L40S")
    data = requests(args.root, args.study, count, PROFILE, mirrored=True)
    data.update(program=program, native=[] if controlled_only else NATIVE,
                methods=list(METHODS), layouts={k: list(v) for k, v in METHODS.items()})
    return data


def prepare(args):
    if args.profile != PROFILE or not args.mirrored:
        raise ValueError("Select the mirrored dspine-depth panel")
    data = design(args, args.count, args.controlled_only)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out/"requests.json", data)
    (args.out/"schedule.tsv").write_text(sequence_file(data))
    if getattr(args, "cross", False):
        print(digest(data), flush=True)
    else:
        print("REGISTERED", digest(data), data["labels"], flush=True)


def collect(args, data):
    if getattr(args, "cross", False):
        from .golem_cross import validate
    else:
        from .golem_study import validate
    return collect_runs(args, data, validate, validate_native)


def collect_runs(args, data, validate_controlled, check_native, *, check_process=None):
    """Check the shared process schedule before applying each study's replay rules."""
    from .native_score import same_card
    from .packet_joint import unpack
    records, receipts = [], []
    owner = build = None
    end = 0
    for method, phase in order(data):
        folder = args.out/method
        if phase is not None:
            folder = folder/f"phase-{phase}"
        info, rows, checks = unpack(folder, digest(data))
        owner = owner or info
        same_card(owner, info)
        if (info["gpu"] != GPUS[args.gpu] or info["release"] != args.out.parent.name
                or info["target"] != TARGET or info["method"] != method or info["phase"] != phase
                or type(info["phase"]) is not type(phase)
                or any(type(info[k]) is not int for k in ("begin_ns", "end_ns"))
                or not end < info["begin_ns"] < info["end_ns"]):
            raise ValueError("Changed device, release, checkpoint or engine order")
        end = info["end_ns"]
        if method == "controlled":
            if digest(read(folder/"requests.json")) != digest(data):
                raise ValueError("Changed controlled requests")
            validate_controlled(folder, data, rows, checks)
        else:
            current = (info["packages"], info["kernel_sha"], info["plugin"])
            if (digest(info["options"]) != digest(sgl_options(method.split("/")[1], data["paths"]))
                    or info["plugin"] != PLUGIN or not re.fullmatch("[a-f0-9]{64}", info["kernel_sha"])
                    or not info["packages"] or (build and build != current)):
                raise ValueError("Changed SGLang configuration or build")
            build = current
            check_native(data, method, phase, rows, checks)
        if check_process is not None:
            check_process(info, rows, checks)
        records.extend(rows)
        receipts.append(sha_file(folder/"complete.json"))
    identity = {k: owner[k] for k in ("gpu", "slurm", "uuid", "host", "driver", "release", "target")}
    return records, identity, receipts


def score(args):
    from transformers import AutoTokenizer
    from .golem_study import SERIAL, BASE, BATCHED
    from .packet_joint import relocate, tables
    data = read(args.out/"requests.json")
    current = design(args, data["count"], data["native"] == [])
    if (getattr(args, "cross", False) and args.plan_sha != digest(data)
            or digest(relocate(current, data["paths"]["target"])) != digest(data)
            or (args.out/"schedule.tsv").read_bytes() != sequence_file(data).encode()):
        raise ValueError("Frozen Golem panel or schedule changed")
    records, identity, receipts = collect(args, data)
    tok = AutoTokenizer.from_pretrained(current["paths"]["target"], local_files_only=True, trust_remote_code=False)
    items = question_block(verified(args.root, tok, args.study), data["count"])

    def grader(index, ids):
        return grade(tok, ids, data["eos"], items[index].gold, data["cap"])

    methods = data["methods"] + data["native"]
    pairs = [(SERIAL, BASE), (SERIAL, BATCHED), (BASE, BATCHED)]
    if data["native"]:
        pairs.extend([("sglang/target", "sglang/dspine"), ("sglang/dspine", BASE), ("sglang/dspine", BATCHED)])
    if getattr(args, "cross", False):
        from .golem_cross import BOTH, PAIRS, PROJECT
        pairs.extend(PAIRS)
        if data["native"]:
            pairs.extend([("sglang/dspine", PROJECT), ("sglang/dspine", BOTH), ("sglang/target", BOTH)])
        if getattr(args, "wide", False):
            from .golem_cross import WIDE, GROUP_WIDE
            pairs.extend([(BASE, WIDE), (BATCHED, GROUP_WIDE), (WIDE, GROUP_WIDE),
                          (BASE, GROUP_WIDE), (SERIAL, GROUP_WIDE), (PROJECT, WIDE),
                          (BOTH, GROUP_WIDE), ("sglang/dspine", WIDE), ("sglang/dspine", GROUP_WIDE),
                          ("sglang/target", GROUP_WIDE)])
    cells = grouped(data, records, methods, grader)
    results = dict(totals=summarize(data, cells, methods, SERIAL),
                   comparisons=contrasts(cells, data["count"], SERIAL, pairs))
    if getattr(args, "cross", False):
        from .golem_cross import interaction
        results["interaction"] = interaction(cells, data["count"])
        if getattr(args, "wide", False):
            results["wide-interaction"] = interaction(cells, data["count"], wide=True)
    tables(args.out, results, dict(identity=identity, plan=digest(data), children=receipts, development=True),
           args.action == "verify")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "controlled", "engine", "score", "verify"))
    for key in ("root", "study", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--gpu", choices=DEVICES, required=True)
    p.add_argument("--count", type=int, choices=(4, 24))
    p.add_argument("--profile", choices=(PROFILE,))
    p.add_argument("--mirrored", action="store_true")
    p.add_argument("--controlled-only", action="store_true")
    p.add_argument("--cross", action="store_true")
    p.add_argument("--wide", action="store_true")
    p.add_argument("--plan-sha")
    p.add_argument("--method", choices=NATIVE)
    p.add_argument("--phase", type=int, choices=(0, 1))
    args = p.parse_args()
    if args.wide and not args.cross:
        p.error("Wide comparisons require the crossed study")
    if args.action == "prepare":
        prepare(args)
    elif args.action in ("score", "verify"):
        score(args)
    else:
        data = read(args.out/"requests.json")
        method = "controlled" if args.action == "controlled" else args.method
        if args.cross:
            from .golem_cross import PROGRAM, run
            if args.wide:
                from .golem_cross import FULL as PROGRAM
            if args.plan_sha != digest(data):
                p.error("Changed factorial registration")
        else:
            from .golem_study import run
            PROGRAM = "golem-batch-v1"
        if (data["program"] != PROGRAM or data["profile"] != PROFILE or not data["mirrored"]
                or (method, args.phase) not in order(data)):
            p.error("Select a process in the registered Golem schedule")
        if args.action == "engine":
            native(args)
        else:
            run(args, data)


if __name__ == "__main__":
    main()
