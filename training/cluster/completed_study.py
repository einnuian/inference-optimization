"""Train the five registered methods on the frozen local-round1 split."""
import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import re
from types import SimpleNamespace

from . import unattended_training as pilot
from .run_released_queue import pinned_environment, rendezvous

METHODS = (*pilot.NATIVE, "experiment2")


def paths(root, method):
    if method not in METHODS:
        raise ValueError(f"Unknown training method: {method}")
    arm = "b-a8" if method == "experiment2" else method
    return arm, root / "data/local-round1", root / "study-local-round1" / f"{method}-s42"


def execute(action, root, method, law=None):
    root = root.resolve()
    source = Path.cwd().resolve()
    if source.parent != root / "source-releases" or not re.fullmatch("[0-9a-f]{40}", source.name):
        raise ValueError("Run from the immutable source release")
    arm, directory, run = paths(root, method)
    env = pinned_environment(source)
    if action == "train" and law is None:
        with (rendezvous(root, env) if arm in pilot.NATIVE else nullcontext(env)) as leased:
            os.environ.update(leased)
            return pilot.train(root, arm, directory, run)
    if action != "responses" or method != "experiment2" or law not in ("greedy", "stochastic"):
        raise ValueError("Specify one response law for an Experiment 2 measurement")
    from .run_reserve_responses import publish_case

    os.environ.update(env)
    plan = pilot.read(run / "execution-plan.json")
    receipt = pilot.read(run / "training-complete.json")
    pilot.input_data(root, directory)
    input_digest = pilot.sha_file(directory.parent / "local-round1-training-inputs.json")
    if (plan["inputs_sha256"] != input_digest or plan["source_commit"] != source.name
            or receipt["plan_sha256"] != pilot.sha_file(run / "execution-plan.json")):
        raise ValueError("The checkpoint producer plan differs from the frozen training inputs")
    case = SimpleNamespace(scope="local-round1 terminal recurrent checkpoint",
                           receipt=run / "training-complete.json", checkpoint=run / "checkpoint.pt",
                           panel=source / "training/released_dev32.json", rows=32, cap=2048,
                           repeats=2, warmup=2, modes=[law])
    publish_case(root, source, arm, law, source.name, case, run / "responses" / law)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "responses"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--law", choices=("greedy", "stochastic"))
    args = parser.parse_args()
    return execute(args.action, args.root, args.method, args.law)


if __name__ == "__main__":
    raise SystemExit(main())
