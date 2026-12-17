"""Verify a local native export against the weights selected by its own training run."""
import json
from pathlib import Path
import re

from .candidate_retention import sha_file

METHODS = ("eagle3", "peagle", "dspark", "dflash")
RECEIPT = "hpml_export.json"
TARGET = "b968826d9c46dd6066d109eabc6255188de91218"


def read(path):
    return json.loads(path.read_text())


def selected_identity(run_dir, method):
    run_dir = Path(run_dir)
    done = read(run_dir / "training-complete.json")
    selected = read(run_dir / "selected.json")
    signature = read(run_dir / "run.json")
    name = f"epoch-{int(selected['epoch']):02d}.pt"
    if (method not in METHODS or done.get("status") != "passed" or done.get("arm") != method
            or done.get("teacher_revision") != TARGET or signature.get("teacher_revision") != TARGET
            or signature.get("method") != method or signature.get("purpose") != "study"
            or done.get("selection") != selected or done.get("candidate") != name
            or selected.get("candidate") != name or not re.fullmatch("[0-9a-f]{40}", done["source_commit"])):
        raise ValueError("Selected candidate and completed native training receipt disagree")
    if done["signature_sha256"] != sha_file(run_dir / "run.json"):
        raise ValueError("The native training signature changed")
    plan = read(run_dir / "execution-plan.json")
    if (done["plan_sha256"] != sha_file(run_dir / "execution-plan.json")
            or plan["arm"] != method or plan["source_commit"] != done["source_commit"]):
        raise ValueError("The native training plan changed")
    ownership = read(run_dir / "candidate-records" / (name + ".json"))
    digest = sha_file(run_dir / name)
    if (ownership.get("state") != "validated" or ownership.get("candidate") != name
            or digest != ownership.get("sha256") or digest != done.get("sha256")):
        raise ValueError("The selected native candidate changed")
    return dict(method=method, target_revision=TARGET, candidate=name, candidate_sha256=digest,
                producer_commit=done["source_commit"], signature_sha256=done["signature_sha256"],
                training_receipt_sha256=sha_file(run_dir / "training-complete.json"))


def export_files(directory):
    paths = list(directory.rglob("*"))
    if any(path.is_symlink() for path in paths):
        raise ValueError("Export contains a link outside its immutable artifact set")
    return {str(p.relative_to(directory)): sha_file(p) for p in sorted(paths)
            if p.is_file() and p != directory / RECEIPT}


def verify_export(directory, *, run_dir, method):
    directory = Path(directory)
    receipt = read(directory / RECEIPT)
    expected = selected_identity(run_dir, method)
    if receipt.get("status") != "passed" or any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError("Export and selected native checkpoint disagree")
    files = export_files(directory)
    if (files != receipt.get("file_sha256") or "config.json" not in files
            or not any(p.endswith(".safetensors") for p in files)):
        raise ValueError("Exported native model files changed or are missing")
    return receipt
