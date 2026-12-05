"""Export a selected native draft candidate with its verified frozen target weights."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
from .native_baselines import NativeObjective, PE_CONFIG
from .candidate_retention import sha_file, write_json
from .native_export_contract import RECEIPT, export_files, selected_identity, verify_export


def restore_candidate(draft, candidate):
    weights = candidate["weights"]
    expected = {name for name, parameter in draft.named_parameters() if parameter.requires_grad}
    if expected != set(weights):
        raise ValueError("The candidate tensor names differ from the draft's trainable weights")
    draft.load_state_dict(weights, strict=False)


def check_reload(draft, directory):
    restored = type(draft).from_pretrained(directory, local_files_only=True, dtype=torch.bfloat16)
    expected = draft.state_dict()
    actual = restored.state_dict()
    if expected.keys() != actual.keys():
        raise ValueError("Reloaded draft has different tensor names")
    for name, original in expected.items():
        loaded = actual[name]
        if original.dtype != loaded.dtype or not torch.equal(original, loaded):
            raise ValueError(f"Reloaded draft tensor differs: {name}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--teacher-snapshot", type=Path, required=True)
    p.add_argument("--deepspec-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--require-completed", action="store_true",
                   help="Bind and verify an export from a completed local-round1 study")
    args = p.parse_args()
    run = json.loads((args.run_dir / "run.json").read_text())
    identity = selected_identity(args.run_dir, run["method"]) if args.require_completed else None
    if args.output.exists():
        if identity is None:
            p.error("Export requires a new output directory")
        verified = verify_export(args.output, run_dir=args.run_dir, method=run["method"])
        if verified["snapshot_sha256"] != sha_file(args.teacher_snapshot):
            raise ValueError("Existing export belongs to a different target snapshot")
        return
    from transformers import AutoModelForCausalLM
    sys.path.insert(0, str(args.deepspec_root.resolve()))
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
    if identity is not None:
        from .cluster.bootstrap_teacher import verify_snapshot
        pins = json.loads(Path(__file__).with_name("released_qwen3_8b.json").read_text())
        if (revision != pins["sources"]["deepspec"]["revision"]
                or run["spec_revision"] != pins["sources"]["speculators"]["revision"]
                or run["pe_config_revision"] != pins["models"]["peagle"]["revision"]
                or candidate.get("method") != run["method"]):
            raise ValueError("Draft source identities differ from the registered recipe")
        for path_to_verify in (Path(__file__).with_name("native_baselines.py"), PE_CONFIG):
            if sha_file(path_to_verify) != run["implementation_sha256"][path_to_verify.name]:
                raise ValueError("Draft architecture source differs from training")
        subprocess.run(["git", "-C", str(args.deepspec_root), "diff", "--quiet", "HEAD"], check=True)
        if run["method"] == "peagle":
            speculators = args.deepspec_root.resolve().parent / "speculators"
            actual = subprocess.check_output(["git", "-C", str(speculators), "rev-parse", "HEAD"], text=True).strip()
            if actual != run["spec_revision"]:
                raise ValueError("P-EAGLE source differs from training")
            subprocess.run(["git", "-C", str(speculators), "diff", "--quiet", "HEAD"], check=True)
            sys.path.insert(0, str(speculators / "src"))
        if verify_snapshot(Path(snap["path"]), snap) != snap["verified_sha256"]:
            raise ValueError("Frozen target assets changed")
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
        if identity is not None:
            check_reload(model.draft, path)
            receipt = dict(identity, status="passed", snapshot_sha256=sha_file(args.teacher_snapshot),
                           deep_revision=revision, spec_revision=run["spec_revision"],
                           model_class=type(model.draft).__name__, roundtrip="all state tensors equal",
                           file_sha256=export_files(path))
            write_json(path / RECEIPT, receipt)
        os.rename(path, args.output)


if __name__ == "__main__":
    main()
