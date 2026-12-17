"""Launch isolated GPU processes for controlled and native two-request timings."""
from __future__ import annotations

import argparse
from pathlib import Path

from ..candidate_retention import write_json
from .artifacts import digest
from .native_panel import schedule
from .paired_benchmark import PROFILES, controlled, panel


def main(*, queue=False, slots=False, grouped=False):
    slots = slots or grouped
    queue = queue or slots
    if queue:
        from .stream_benchmark import controlled as benchmark, panel as freeze
    else:
        benchmark, freeze = controlled, panel
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "controlled", "engine", "score"))
    parser.add_argument("--gpu", choices=("A6000", "L40", "L40S"), required=True)
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--count", type=int, choices=(8, 30) if queue else (8, 24))
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method", choices=("sglang/target", "sglang/dspine"))
    parser.add_argument("--mirrored", action="store_true")
    parser.add_argument("--phase", type=int, choices=(0, 1))
    args = parser.parse_args()
    if args.action == "prepare":
        options = {"limit": 4} if slots else {}
        if grouped:
            options["grouped"] = True
        data = freeze(args.root, args.study, args.count, args.profile, args.mirrored, **options)
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out/"requests.json", data)
        with (args.out/"schedule.tsv").open("x") as stream:
            for method, phase in schedule(args.profile):
                print(method, "-" if phase is None else phase, sep="\t", file=stream)
        if queue:
            print("FROZEN QUEUE", data["orders"], data["active_limit"], digest(data))
        else:
            print("FROZEN PAIRS", data["pairs"], digest(data))
    elif args.action == "engine":
        if queue:
            from .stream_benchmark import native as measure
        else:
            from .paired_native import measure
        measure(args)
    elif args.action == "controlled":
        benchmark(args)
    else:
        if queue:
            from .stream_score import score
        else:
            from .paired_score import score
        score(args)


if __name__ == "__main__":
    main()
