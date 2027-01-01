"""Compare two Golem drafts and released SGLang engines on one 24-request wave."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import re
import sys

from ..candidate_retention import write_json
from . import golem_joint
from .artifacts import digest, read
from .golem_joint import DEVICES, NATIVE, PROFILE, order, sequence_file
from .math_panel import CAP, grade, verified
from .native_engine import SGL_PACKAGES
from .native_panel import question_block

PROGRAM = "golem-queue-v1"
CROSSED = "golem-queue-cross-v1"
COUNT = 24
# Rotate the four qualification prompts so each new quartet changes its slot assignments.
WARM_ORDER = tuple((i + i//4) % 4 for i in range(COUNT))


def methods(data):
    if data.get("program", PROGRAM) == PROGRAM:
        from .golem_study import METHODS
        return METHODS
    if data["program"] == CROSSED:
        from .golem_cross import ALL
        return ALL
    raise ValueError("Unexpected queue registration")


def design(args):
    from .packet_layout import CAPACITY
    release = args.out.parent.name
    if not re.fullmatch("[0-9a-f]{40}", release):
        raise ValueError("Use a private run directory under the measured Git commit")
    data = golem_joint.design(args, COUNT, False)
    if (data["labels"] != list(map(str, range(8, 32))) or data["workload"] != "gsm8k"
            or data["cap"] != CAP or len(data["inputs"]) != COUNT or len(data["warm"]) != 2
            or len({tuple(x) for x in data["inputs"]}) != COUNT
            or max(max(map(len, data["inputs"])), sum(map(len, data["warm"]))) + CAP + 63 > CAPACITY):
        raise ValueError("Expected the 24 screened development questions and full answers")
    data["program"] = CROSSED if getattr(args, "cross", False) else PROGRAM
    layouts = methods(data)
    data.update(release=release, gpu=args.gpu, slots=4, methods=list(layouts),
                layouts={k: list(v) for k, v in layouts.items()},
                waves=[list(range(COUNT)), list(reversed(range(COUNT)))],
                controlled_order=[list(layouts), list(reversed(layouts))])
    return data


def prepare(args):
    if args.profile != PROFILE or args.count != COUNT or not args.mirrored:
        raise ValueError("Use --mirrored dspine-depth with 24 requests")
    data = design(args)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out/"requests.json", data)
    (args.out/"schedule.tsv").write_text(sequence_file(data))
    print("REGISTERED", digest(data), data["labels"], file=sys.stderr, flush=True)
    print(digest(data), flush=True)


def check_process(info, rows, checks):
    """Each process must contain its complete sequence of timed calls."""
    native = info["method"] in NATIVE
    if native and info["packages"] != SGL_PACKAGES:
        raise ValueError("Changed SGLang package versions")
    measured = rows + (checks if native else checks["queue_warm"])
    # Allow one millisecond for differences between the two host clock APIs.
    seconds = math.fsum(row["seconds"] for row in measured)
    if seconds*1e9 > info["end_ns"] - info["begin_ns"] + 1_000_000:
        raise ValueError("Recorded waves exceed the process lifetime")


def score(args):
    from transformers import AutoTokenizer
    from . import golem_queue_controlled, golem_queue_metrics, golem_queue_native
    from .packet_joint import relocate, tables

    data = read(args.out/"requests.json")
    current = design(args)
    if (getattr(args, "plan_sha", None) not in (None, digest(data))
            or digest(relocate(current, data["paths"]["target"])) != digest(data)
            or (args.out/"schedule.tsv").read_bytes() != sequence_file(data).encode()):
        raise ValueError("Changed queue plan or process schedule")
    records, identity, receipts = golem_joint.collect_runs(
        args, data, golem_queue_controlled.validate, golem_queue_native.validate, check_process=check_process)
    tok = AutoTokenizer.from_pretrained(current["paths"]["target"], local_files_only=True, trust_remote_code=False)
    items = question_block(verified(args.root, tok, args.study), COUNT)

    def grader(index, ids):
        return grade(tok, ids, data["eos"], items[index].gold, data["cap"])

    results = golem_queue_metrics.summarize(data, records, grader)
    tables(args.out, results, dict(identity=identity, plan=digest(data), children=receipts,
                                   development=True, program=data["program"]), args.action == "verify")


def main(argv=None):
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("action", choices=("prepare", "controlled", "engine", "score", "verify"))
    for key in ("root", "study", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--gpu", choices=DEVICES, required=True)
    p.add_argument("--count", type=int, choices=(COUNT,))
    p.add_argument("--profile", choices=(PROFILE,))
    p.add_argument("--mirrored", action="store_true")
    p.add_argument("--method", choices=NATIVE)
    p.add_argument("--phase", type=int, choices=(0, 1))
    p.add_argument("--plan-sha")
    p.add_argument("--cross", action="store_true")
    args = p.parse_args(argv)
    if args.action == "prepare":
        prepare(args)
    elif args.action in ("score", "verify"):
        score(args)
    else:
        data = read(args.out/"requests.json")
        method = "controlled" if args.action == "controlled" else args.method
        program = CROSSED if args.cross else PROGRAM
        if (digest(data) != args.plan_sha or data["program"] != program or data["profile"] != PROFILE
                or data["mirrored"] is not True
                or data["count"] != COUNT or data["slots"] != 4 or data["gpu"] != args.gpu
                or data["release"] != args.out.parent.name or data["release"] != os.environ.get("REUSE_COMMIT")
                or not os.environ.get("SLURM_JOB_ID") or data["native"] != NATIVE
                or args.action == "controlled" and args.method is not None
                or (method, args.phase) not in order(data)):
            p.error("Select a registered queue process in the measured Slurm allocation")
        if args.action == "engine":
            from .golem_queue_native import run
            run(args)
        else:
            from .golem_queue_controlled import run
            run(args, data)


if __name__ == "__main__":
    main()
