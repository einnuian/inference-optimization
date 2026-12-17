"""Bind complete-response measurements to a finished pilot or a two-update qualification run."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace

from ..candidate_retention import sha_file, write_json
from ..measure_reserve_responses import run as measure
from ..qualification_probe import allocation
from ..qualify_h100 import check_state
from ..released_development import PANEL
from .run_released_queue import pinned_environment


TARGET = "b968826d9c46dd6066d109eabc6255188de91218"
PILOTS = ("b-a8", "b-a32", "b-a128")


def registered_case(root, release, arm, law):
    if arm == "qualification" and law == "both":
        directory = root / "qualification/training-v2"
        return SimpleNamespace(scope="two-update qualification", receipt=directory / "restart-b.passed.json",
            checkpoint=directory / "short-b/checkpoint.pt", panel=release / "training/reserve_response_smoke2.json",
            rows=2, cap=32, repeats=1, warmup=1, modes=["greedy", "stochastic"])
    if arm in PILOTS and law in ("greedy", "stochastic"):
        directory = root / "study-v1/10k" / f"{arm}-s42"
        return SimpleNamespace(scope="10K terminal pilot", receipt=directory / "training-complete.json",
            checkpoint=directory / "checkpoint.pt", panel=release / "training/released_dev32.json",
            rows=32, cap=2048, repeats=2, warmup=2, modes=[law])
    raise ValueError("Use both laws for qualification or one law for a registered one-pass pilot")


def identify_weights(case, arm, pilot_source):
    receipt = json.loads(case.receipt.read_text())
    if receipt.get("status") != "passed":
        raise ValueError("The checkpoint producer has no passing receipt")
    if arm == "qualification":
        ident = receipt["identity"]
        expected = receipt["result"]["state"]
        if (ident["method"], ident["stage"], ident["teacher_revision"]) != ("b", "restart", TARGET):
            raise ValueError("Unexpected training qualification receipt")
        if expected["checkpoint_step"] != 2 or check_state(case.checkpoint, "b") != expected:
            raise ValueError("Qualification weights differ from the recorded two-update optimizer state")
        return expected["checkpoint_step"], None
    if (receipt["arm"], receipt["teacher_revision"], receipt["source_commit"]) != (arm, TARGET, pilot_source):
        raise ValueError("The terminal pilot receipt belongs to different training")
    if receipt["signature_sha256"] != sha_file(case.checkpoint.parent / "run-signature.json"):
        raise ValueError("The training signature changed after the pilot finished")
    return receipt["optimizer"]["checkpoint_step"], receipt["checkpoint_sha256"]


def check_artifacts(folder, identity):
    receipt = json.loads((folder / "complete.json").read_text())
    if receipt["status"] != "passed" or receipt["identity"] != identity:
        raise ValueError("Existing response evidence belongs to a different measurement")
    if set(receipt["files"]) != {"run.json", "responses.jsonl", "summary.json", "conditional-drift.json"}:
        raise ValueError("Existing response evidence lacks required files")
    for name, digest in receipt["files"].items():
        if sha_file(folder / name) != digest:
            raise ValueError(f"Completed response evidence changed: {name}")


def publish(root, release, arm, law, pilot_source):
    case = registered_case(root, release, arm, law)
    folder = root / "measurements/reserve-responses" / release.name / arm / law
    return publish_case(root, release, arm, law, pilot_source, case, folder)


def publish_case(root, release, arm, law, pilot_source, case, folder):
    step, expected_sha = identify_weights(case, arm, pilot_source)
    snapshot_path = root / "teacher-snapshot.json"
    acquisition_path = root / "teacher-acquisition.json"
    snapshot = json.loads(snapshot_path.read_text())
    acquisition = json.loads(acquisition_path.read_text())
    if (snapshot["revision"] != TARGET or snapshot["model_id"] != "Qwen/Qwen3-8B"
            or acquisition.get("status") != "passed" or acquisition["revision"] != TARGET
            or acquisition["snapshot"] != snapshot["path"] or not snapshot["verified_sha256"]
            or acquisition["verified_files"] != len(snapshot["verified_sha256"])):
        raise ValueError("Teacher acquisition and verified snapshot assets disagree")
    identity = {"scope": case.scope, "arm": arm, "law": law, "source_commit": release.name,
                "producer_commit": pilot_source, "producer_receipt_sha256": sha_file(case.receipt),
                "target_revision": TARGET, "snapshot_sha256": sha_file(snapshot_path),
                "acquisition_sha256": sha_file(acquisition_path), "checkpoint": str(case.checkpoint), "step": step,
                "panel_sha256": sha_file(case.panel), "cap": case.cap, "repeats": case.repeats}
    if folder.exists():
        check_artifacts(folder, identity)
        return
    allocation()
    if arm in PILOTS and case.panel.resolve() != PANEL.resolve():
        raise ValueError("Use the panel from the immutable benchmark release")
    folder.parent.mkdir(parents=True, exist_ok=True)
    # An interrupted worker leaves its partial raw rows for diagnosis. Only a complete
    # benchmark becomes visible at the descriptor's registered result path.
    attempt = Path(tempfile.mkdtemp(prefix=f".{law}-attempt-", dir=folder.parent))
    data = attempt / "data"
    args = SimpleNamespace(checkpoint=case.checkpoint, teacher_snapshot=root / "teacher-snapshot.json",
        panel=case.panel, out=data, decode=case.modes, temperature=None, max_new_tokens=case.cap,
        repeats=case.repeats, warmup_prompts=case.warmup, seed=42, profile_rounds=False)
    try:
        measure(args)
        run = json.loads((data / "run.json").read_text())
        summary = json.loads((data / "summary.json").read_text())
        if (run["target_revision"] != TARGET or run["target_snapshot_sha256"] != identity["snapshot_sha256"]
                or run["update"] != step or run["panel_sha256"] != identity["panel_sha256"]
                or run["panel_size"] != case.rows or run["decode"] != case.modes or run["gpu_count"] != 1
                or run["training_purpose"] != ("qualification" if arm == "qualification" else "study")
                or run["max_new_tokens"] != case.cap or run["repeats"] != case.repeats
                or not re.fullmatch("[0-9a-f]{64}", run["checkpoint_sha256"])
                or (expected_sha is not None and run["checkpoint_sha256"] != expected_sha)):
            raise ValueError("The measured checkpoint or protocol differs from the registered request")
        files = {name: sha_file(data / name) for name in ("run.json", "responses.jsonl", "summary.json", "conditional-drift.json")}
        count = case.rows * case.repeats
        if (summary["greedy_mismatches"] or summary["greedy_pairs"] != (count if "greedy" in case.modes else 0)
                or summary["conditional_drift_sha256"] != files["conditional-drift.json"]
                or summary["responses_sha256"] != files["responses.jsonl"]
                or set(summary["totals"]) != set(case.modes)):
            raise ValueError("The benchmark summary lacks matched response evidence")
        for mode in case.modes:
            pair = summary["totals"][mode]
            if set(pair) != {"qwen", "reserve"} or any(row["requests"] != count for row in pair.values()):
                raise ValueError("The response benchmark did not cover every registered arm and prompt")
        write_json(data / "complete.json", {"status": "passed", "identity": identity, "files": files,
                   "checkpoint_sha256": run["checkpoint_sha256"], "gpu_uuid": run["gpu_uuid"]})
        data.rename(folder)
    finally:
        # Failed and interrupted runs retain their raw rows for diagnosis.
        if not any(attempt.iterdir()):
            attempt.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=(*PILOTS, "qualification"))
    parser.add_argument("--law", required=True, choices=("both", "greedy", "stochastic"))
    parser.add_argument("--producer-commit", required=True)
    args = parser.parse_args()
    root, release = args.root.resolve(), Path.cwd().resolve()
    if (release.parent != root / "source-releases" or not re.fullmatch("[a-f0-9]{40}", release.name)
            or not re.fullmatch("[a-f0-9]{40}", args.producer_commit)):
        parser.error("Run within the immutable benchmark release and specify the producer's full commit")
    os.environ.update(pinned_environment(release))
    publish(root, release, args.arm, args.law, args.producer_commit)


if __name__ == "__main__":
    main()
