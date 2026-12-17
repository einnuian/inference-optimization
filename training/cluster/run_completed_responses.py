"""Measure the completed Experiment 2 checkpoint with a separately pinned inference release."""
import argparse
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace

from ..candidate_retention import sha_file
from . import unattended_training as training
from .run_released_queue import pinned_environment
from .run_reserve_responses import publish_case


def checked_case(root, source, producer_commit, law):
    directory = root / "data/local-round1"
    run = root / "study-local-round1/experiment2-s42"
    training.input_data(root, directory)
    plan = json.loads((run / "execution-plan.json").read_text())
    receipt = json.loads((run / "training-complete.json").read_text())
    if (plan["inputs_sha256"] != sha_file(root / "data/local-round1-training-inputs.json")
            or plan["source_commit"] != producer_commit or plan["arm"] != "b-a8"
            or receipt["plan_sha256"] != sha_file(run / "execution-plan.json")):
        raise ValueError("The checkpoint producer differs from the frozen completed-corpus training plan")
    return SimpleNamespace(scope="local-round1 terminal recurrent checkpoint",
                           receipt=run / "training-complete.json", checkpoint=run / "checkpoint.pt",
                           panel=source / "training/released_dev32.json", rows=32, cap=2048,
                           repeats=2, warmup=2, modes=[law])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--law", choices=("greedy", "stochastic"), required=True)
    parser.add_argument("--producer-commit", required=True)
    args = parser.parse_args()
    root, source = args.root.resolve(), Path.cwd().resolve()
    if (source.parent != root / "source-releases" or not re.fullmatch("[0-9a-f]{40}", source.name)
            or not re.fullmatch("[0-9a-f]{40}", args.producer_commit)):
        parser.error("Use an immutable inference release and the full training commit")
    os.environ.update(pinned_environment(source))
    case = checked_case(root, source, args.producer_commit, args.law)
    publish_case(root, source, "b-a8", args.law, args.producer_commit, case,
                 root / "study-local-round1/experiment2-s42/responses" / args.law)


if __name__ == "__main__":
    main()
