"""Build inactive optimized-serving descriptors for the two native-qualified V2 routes."""
import argparse
import json
from pathlib import Path
import re
import sys

from build_released_units import source_hashes, worker_module


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkout", "training-root", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--revision", required=True)
    args = p.parse_args()
    checkout = args.checkout.resolve()
    root, revision, output = args.training_root, args.revision, args.output.resolve()
    if not root.is_absolute() or not re.fullmatch("[a-f0-9]{40}", revision) or output.name == "queue":
        p.error("Pass an absolute training root, full commit and inactive candidate directory")
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(checkout))
    from training.cluster.run_serving_pair import stages
    from training.qualify_development_serving import ROUTES
    worker = worker_module(checkout)
    python = str(root.parent / "envs/hspec-cu129-py313/bin/python")
    gates = root / "qualification/released-v1"
    dest = root / "qualification/released-v2"
    assets = ["training/released_qwen3_8b.json", "training/released_peagle_scheduler.py"]
    for i, method in enumerate(ROUTES, 1):
        stem = f"025-{i}-v2-{method}-{revision[:8]}"
        argv = [python, "-m", "training.cluster.run_serving_pair", "--method", method,
                "--root", str(root), "--gates", str(gates), "--output", str(dest)]
        children = stages(method, root, gates, dest, python)
        hashes = source_hashes(checkout, revision, [argv, *children], assets, worker)
        descriptor = {"id": stem, "source_commit": revision, "cwd": str(root / "source-releases" / revision),
                      "argv": argv, "resume_argv": argv, "source_hashes": hashes, "child_argvs": children,
                      "prerequisites": [str(gates / method / "comparison.json")],
                      "reviewer": None, "review_status": "candidate"}
        worker.verify({**descriptor, "cwd": str(checkout), "reviewer": "gpt-6.2-astra", "review_status": "passed"})
        file = output / (stem + ".candidate.json")
        data = json.dumps(descriptor, indent=2) + "\n"
        if file.exists() and file.read_text() != data:
            raise ValueError(f"Inactive candidate differs from existing {file.name}")
        file.write_text(data)


if __name__ == "__main__":
    main()
