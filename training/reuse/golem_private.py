"""Measure grouped attention or wide projections after a verified four-question pilot."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re

from ..candidate_retention import sha_file
from . import golem_tiles, private_graph, wide_graph
from .artifacts import GPUS, read
from .golem_joint import DEVICES


def verify_pilot(args, release, graph):
    """Reconstruct the pilot with its recorded GPU and the current panel."""
    receipt = args.pilot/"complete.json"
    checksum = sha_file(receipt)
    identity = read(receipt)["identity"]
    if identity["release"] != release:
        raise ValueError("Use a pilot from the same release")
    if identity.get("method") != graph.PROGRAM:
        raise ValueError("Use a pilot from the same program")
    gpu = next((name for name in DEVICES if GPUS[name] == identity["gpu"]), None)
    if gpu is None:
        raise ValueError("Unsupported pilot GPU")
    pilot = argparse.Namespace(action="verify", count=4, root=args.root, study=args.study,
                               gpu=gpu, out=args.pilot, pilot=None)
    plan = golem_tiles.register(pilot, graph)
    golem_tiles.verify(pilot, plan, graph)
    if sha_file(receipt) != checksum:
        raise ValueError("Pilot receipt changed during verification")
    return checksum


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("action", choices=("measure", "verify"))
    for name in ("root", "study", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--gpu", choices=DEVICES, required=True)
    parser.add_argument("--count", type=int, choices=(4, 24), required=True)
    parser.add_argument("--pilot", type=Path, help="Supply the four-question run directory for 24 questions.")
    parser.add_argument("--wide", action="store_true", help="Measure the wide projection graph.")
    args = parser.parse_args(argv)
    graph = wide_graph if args.wide else private_graph
    if (args.count == 24) != (args.pilot is not None):
        parser.error("Require --pilot for 24 questions and omit it for four.")
    release = args.out.parent.name
    if not re.fullmatch("[a-f0-9]{40}", release):
        parser.error("Place the run under its 40-digit hexadecimal release directory.")
    if args.action == "measure" and os.environ.get("REUSE_COMMIT") != release:
        parser.error("Select the output directory for the active REUSE_COMMIT.")
    checksum = verify_pilot(args, release, graph) if args.pilot is not None else None
    data = golem_tiles.register(args, graph)
    if checksum is not None:
        data["pilot_sha256"] = checksum
    if args.action == "measure":
        golem_tiles.run(args, data, graph)
    golem_tiles.verify(args, data, graph)


if __name__ == "__main__":
    main()
