"""Reconstruct and execute the approved selection arguments inside the measured GPU process."""
import argparse
from pathlib import Path
from .unattended_training import cli
from ..select_reserve_checkpoint import LAWS, read, registry, selection_plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--law", choices=LAWS, required=True)
    args = p.parse_args()
    path = args.plan.resolve()
    run = path.parent
    registered = read(path)
    root = Path.cwd().resolve().parents[1]
    sig, candidates = registry(run)
    if run.parent.parent != root / "study-v1" or run.parent.name not in ("10k","100k") or path.name != "selection-plan.json":
        raise ValueError("Use the registered pilot selection plan")
    checked = selection_plan(run,sig,candidates,root/"data/screened-v1"/run.parent.name/"validation-selection.jsonl",
                             root/"teacher-snapshot.json",Path(registered["evaluation_python"]))
    if checked != registered:
        raise ValueError("Candidate, corpus, runtime or selection plan changed before measurement")
    from ..measure_reserve_candidates import main as measure
    with cli(checked["python_arguments"][LAWS.index(args.law)][2:]):
        measure()


if __name__ == "__main__":
    main()
