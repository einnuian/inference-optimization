"""Export a selected native draft candidate with its verified frozen target weights."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
from .native_baselines import NativeObjective


def restore_candidate(draft, candidate):
    weights = candidate["weights"]
    expected = {name for name, parameter in draft.named_parameters() if parameter.requires_grad}
    if expected != set(weights):
        raise ValueError("The candidate tensor names differ from the draft's trainable weights")
    draft.load_state_dict(weights, strict=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--teacher-snapshot", type=Path, required=True)
    p.add_argument("--deepspec-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Export requires a new output directory")
    from transformers import AutoModelForCausalLM
    sys.path.insert(0, str(args.deepspec_root.resolve()))
    run = json.loads((args.run_dir / "run.json").read_text())
    selected = json.loads((args.run_dir / "selected.json").read_text())
    path = args.run_dir / f"epoch-{int(selected['epoch']):02d}.pt"
    if path.name != selected["candidate"]:
        raise ValueError("Invalid selection record")
    candidate = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
    snap = json.loads(args.teacher_snapshot.read_text())
    revision = subprocess.check_output(["git", "-C", str(args.deepspec_root), "rev-parse", "HEAD"], text=True).strip()
    if (candidate["signature"] != run or candidate["epoch"] != selected["epoch"]
            or snap["model_id"] != "Qwen/Qwen3-8B" or snap["revision"] != run["teacher_revision"]
            or Path(snap["path"]).name != snap["revision"] or revision != run["deep_revision"]):
        raise ValueError("Selection, target or method source differs from the training run")
    teacher = AutoModelForCausalLM.from_pretrained(
        snap["path"], local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16).eval()
    model = NativeObjective(run["method"], teacher, args.deepspec_root, snap["path"],
                            smoke_anchors=run["smoke_anchors"]).to(torch.bfloat16)
    del teacher
    restore_candidate(model.draft, candidate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as scratch:
        path = Path(scratch) / "model"
        model.draft.save_pretrained(path)
        (path / "hpml_selection.json").write_text(json.dumps(
            {"training":run, "selection":selected}, indent=2) + "\n")
        os.rename(path, args.output)


if __name__ == "__main__":
    main()
