"""Publish paired response measurements from a completed native training run."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import re
import signal
import sys
import tempfile
from uuid import UUID

from ..candidate_retention import sha_file, write_json
from ..native_export_contract import METHODS, RECEIPT, TARGET, verify_export
from ..released_development import PANEL_SHA
from .run_released_queue import pinned_environment, rendezvous, run_child, terminate


def command(root, method, law, output, python):
    return [str(python), "-m", "training.measure_native_responses", "--root", str(root),
            "--method", method, "--law", law, "--out", str(output), "--temperature", "1.0"]


def checked_measurement(folder, identity):
    complete = json.loads((folder / "complete.json").read_text())
    required = {"run.json", "responses.jsonl", "summary.json"}
    if (complete.get("status") != "passed" or complete.get("method") != identity["method"]
            or complete.get("law") != identity["law"]
            or complete.get("export_receipt_sha256") != identity["export_receipt_sha256"]
            or set(complete.get("files", {})) != required):
        raise ValueError("Native measurement completion belongs to another model or protocol")
    for name, digest in complete["files"].items():
        if sha_file(folder / name) != digest:
            raise ValueError(f"Native response artifact changed: {name}")
    run = json.loads((folder / "run.json").read_text())
    expected = {k: identity[k] for k in ("method", "law", "target_revision", "candidate_sha256",
                                        "export_receipt_sha256", "panel_sha256")}
    expected.update(cap=2048, repeats=2, rows=32, warmup=2, target_temperature=1.0, gpu_count=1,
                    sampling_temperature=0.0 if identity["law"] == "greedy" else 1.0)
    if (any(run.get(k) != v for k, v in expected.items())
            or not isinstance(run.get("gpu_uuid"), str) or UUID(run["gpu_uuid"]).int == 0
            or run["gpu_uuid"] != complete.get("gpu_uuid")):
        raise ValueError("Native response measurement differs from the registered comparison")
    summary = json.loads((folder / "summary.json").read_text())
    if (summary.get("requests_per_arm") != 64 or summary.get("greedy_mismatches")
            or summary.get("greedy_pairs") != (64 if identity["law"] == "greedy" else 0)):
        raise ValueError("Native response measurement lacks complete paired evidence")
    return sha_file(folder / "complete.json")


def publish(root, source, method, law, producer_commit):
    run = root / "study-local-round1" / f"{method}-s42"
    exported = run / "export"
    weights = verify_export(exported, run_dir=run, method=method)
    if weights["producer_commit"] != producer_commit:
        raise ValueError("The exported checkpoint belongs to different training")
    snapshot = root / "teacher-snapshot.json"
    if sha_file(snapshot) != weights["snapshot_sha256"]:
        raise ValueError("The exported drafter uses a different target snapshot")
    identity = dict(method=method, law=law, source_commit=source.name, producer_commit=producer_commit,
                    target_revision=TARGET, candidate_sha256=weights["candidate_sha256"],
                    export_receipt_sha256=sha_file(exported / RECEIPT), panel_sha256=PANEL_SHA)
    folder = run / "responses" / law
    if folder.exists():
        digest = checked_measurement(folder, identity)
        previous = json.loads((folder / "publication.json").read_text())
        if previous != {"status": "passed", "identity": identity, "completion_sha256": digest}:
            raise ValueError("Published native response evidence belongs to a different source release")
        return 0
    from ..qualification_probe import allocation
    allocation()
    folder.parent.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix=f".{law}-attempt-", dir=folder.parent))
    output = attempt / "data"
    stop = {"signal": None, "child": None}
    def stopping(signum, frame):
        stop["signal"] = signum
        terminate(stop["child"])
    old_handlers = {sig: signal.signal(sig, stopping) for sig in (signal.SIGUSR1, signal.SIGTERM)}
    env = pinned_environment(source)
    try:
        with (rendezvous(root, env) if method != "peagle" else nullcontext(env)) as leased:
            leases = [int(leased[name]) for name in ("HPML_WORK_LEASE_FD", "HPML_MASTER_PORT_FD") if name in leased]
            status = run_child(command(root, method, law, output, sys.executable), leased, leases, stop)
        if status:
            return status
        digest = checked_measurement(output, identity)
        write_json(output / "publication.json", {"status": "passed", "identity": identity, "completion_sha256": digest})
        output.rename(folder)
        return 75 if stop["signal"] else 0
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
        if not any(attempt.iterdir()):
            attempt.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--law", choices=("greedy", "stochastic"), required=True)
    parser.add_argument("--producer-commit", required=True)
    args = parser.parse_args()
    root, source = args.root.resolve(), Path.cwd().resolve()
    if (source.parent != root / "source-releases" or not re.fullmatch("[0-9a-f]{40}", source.name)
            or not re.fullmatch("[0-9a-f]{40}", args.producer_commit)):
        parser.error("Use the immutable source release and the full training commit")
    os.environ.update(pinned_environment(source))
    return publish(root, source, args.method, args.law, args.producer_commit)


if __name__ == "__main__":
    raise SystemExit(main())
