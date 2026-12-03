"""Run CPU generation audits and publish verified nested training inputs."""

from __future__ import annotations

import argparse
import fcntl
import importlib.metadata
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import tempfile

from . import audit_generation, corpus_sources
from .regenerated_rows import RegeneratedRows
from .screened_inputs import checked_manifest
from .training_eligibility import EligibleTrainingTurns


TEACHER = audit_generation.REVISION
CORPUS_SHA = "7b33b65e99f0f4453884d106825cf134bd3061b821acba65ada469b2dec26bb8"
AUDIT_SHA = "a98c3c67f6e1123c5895a50127c87b20a59792d3c6ca4fd74000e6c0679aa496"
SPLIT_SIZE = {
    "10k": 10000,
    "100k": 100000,
    "full": 791672,
    "validation_selection": 21992,
    "validation_calibration": 21992,
}
RUNGS = ("10k", "100k", "full")
DEPENDENCIES = {"ijson": "3.4.0.post0", "pyahocorasick": "2.2.0"}


def write_receipt(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode()
    if path.exists() and path.read_bytes() == data:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_bytes())


def verify_corpus(root):
    corpus = root / "data/grouped-final"
    manifest = corpus / "manifest.json"
    if corpus_sources.sha_file(manifest) != CORPUS_SHA:
        raise ValueError("The source corpus is outside the registered execution")
    record = read_json(manifest)
    sizes = {name: record["nested_rows"]["train-" + name] for name in ("10k", "100k")}
    sizes.update(
        full=record["split_rows"]["train"],
        validation_selection=record["split_rows"]["validation_selection"],
        validation_calibration=record["split_rows"]["validation_calibration"],
    )
    if sizes != SPLIT_SIZE:
        raise ValueError("Source split counts disagree with the registered generation schedule")
    return record


def intervals(start, stop, width):
    if not (0 <= start < stop and width > 0):
        raise ValueError("Invalid generation range or chunk size")
    for lo in range(start, stop, width):
        yield lo, min(lo + width, stop)


def new_chunks(root, rung, width):
    limits = {
        "10k": (8, SPLIT_SIZE["10k"]),
        "100k": (SPLIT_SIZE["10k"], SPLIT_SIZE["100k"]),
        "full": (SPLIT_SIZE["100k"], SPLIT_SIZE["full"]),
    }
    splits = [("train", *limits[rung])]
    if rung == "10k":
        splits.append(("validation_selection", 0, SPLIT_SIZE["validation_selection"]))
    if rung == "full":
        splits.append(("validation_calibration", 0, SPLIT_SIZE["validation_calibration"]))
    for split, first, last in splits:
        for lo, hi in intervals(first, last, width):
            directory = root / "data/generation-v1" / rung / split / f"{lo:07d}-{hi:07d}"
            yield split, lo, hi, directory


def exports_for_rung(root, rung, width):
    if rung == "10k":
        yield "train", 0, 8, root / "qualification/training-v2/generation"
    yield from new_chunks(root, rung, width)


def check_exports(root, rung, width):
    corpus = verify_corpus(root)
    records = []
    for split, lo, hi, path in exports_for_rung(root, rung, width):
        receipt = audit_generation.publish(path, root / "teacher-snapshot.json")
        manifest = read_json(path / "manifest.json")
        actual = manifest["identity"]
        source = ("train-" + rung if split == "train" else split.replace("_", "-")) + ".jsonl"
        stage = {"10k": "pilot", "100k": "development", "full": "final"}[rung]
        if (
            actual["batch_size"] != (1 if rung == "10k" and split == "train" and lo == 0 else 16)
            or actual["stage"] != stage
            or actual["start_index"] != lo
            or actual["stop_index"] != hi
            or actual["split"] != split
            or actual["shard_index"] != 0
            or actual["num_shards"] != 1
            or actual["corpus_manifest_sha256"] != CORPUS_SHA
            or actual["source_sha256"] != corpus["files"][source]
            or actual["coverage_status"] != "registered-native-protocol"
            or manifest["conversations"] != hi - lo
        ):
            raise ValueError(f"Generated export does not cover its registered source interval: {path}")
        records.append(
            dict(
                path=str(path.relative_to(root)),
                manifest_sha256=corpus_sources.sha_file(path / "manifest.json"),
                audit_sha256=corpus_sources.sha_file(receipt),
            )
        )
    result = dict(
        status="passed",
        rung=rung,
        target_revision=TEACHER,
        corpus_sha256=CORPUS_SHA,
        chunk_size=width,
        checked_exports=records,
    )
    write_receipt(root / "data/generation-v1" / (rung + "-audit.json"), result)


def dependency_target(root):
    return root / "envs/generated-screen-py313"


def load_dependencies(root):
    path = dependency_target(root)
    sys.path.insert(0, str(path))
    for pkg, version in DEPENDENCIES.items():
        if importlib.metadata.version(pkg) != version:
            raise RuntimeError(f"Unexpected {pkg} version in screening environment")
    import ahocorasick
    import ijson
    import pyarrow

    return {
        pkg: importlib.metadata.version(pkg) for pkg in (*DEPENDENCIES, "pyarrow", "transformers", "vllm")
    }


def prepare_dependencies(root):
    target = dependency_target(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    with (target.parent / "generated-screen.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                install = Path(tmp) / "wheels"
                uv = root.parent / "envs/uv-bootstrap/bin/uv"
                subprocess.run(
                    [
                        str(uv),
                        "pip",
                        "install",
                        "--python",
                        sys.executable,
                        "--target",
                        str(install),
                        "--only-binary",
                        ":all:",
                        "--no-deps",
                        *[f"{key}=={val}" for key, val in DEPENDENCIES.items()],
                    ],
                    check=True,
                )
                (install / ".ready").touch()
                install.rename(target)
        versions = load_dependencies(root)
        write_receipt(
            root / "data/generation-v1/screen-runtime.json",
            dict(status="passed", packages=versions, executable=sys.executable),
        )


def verify_screen(output, rung, splits, manifest_shas, previous):
    record = read_json(output / "manifest.json")
    expected_previous = corpus_sources.sha_file(previous / "manifest.json") if previous else None
    if (
        record["rung"] != rung
        or record["splits"] != splits
        or record["core"]["target_revision"] != TEACHER
        or record["core"]["corpus_manifest_sha256"] != CORPUS_SHA
        or record["core"]["screening_script_sha256"]
        != "d6fa606e128e07f05df25520fc35a5ea8f368adf82d4443fcfedafa6f9647206"
        or record["core"]["generation_policy"]["script_sha256"] != audit_generation.GENERATOR_SHA256
        or record["coverage_status"] != "registered-native-protocol"
        or record["previous_manifest_sha256"] != expected_previous
        or sorted(v["manifest_sha256"] for v in record["generation_exports"]) != sorted(manifest_shas)
    ):
        raise ValueError(f"The screened export differs from the registered rung: {output}")
    required = {"train.jsonl", "validation-selection.jsonl"}
    if "validation_calibration" in splits:
        required.add("validation-calibration.jsonl")
    if not required.issubset(record["files"]):
        raise ValueError("Incomplete screened data inventory")
    for name, sha in record["files"].items():
        if Path(name).name != name or corpus_sources.sha_file(output / name) != sha:
            raise ValueError(f"Screened file integrity failure: {name}")
    return record


def screen(root, rung, width):
    from . import screen_generated

    load_dependencies(root)
    verify_corpus(root)
    destination = root / "data/screened-v1"
    output = destination / rung
    destination.mkdir(parents=True, exist_ok=True)
    prior_index = RUNGS.index(rung) - 1
    previous = destination / RUNGS[prior_index] if prior_index >= 0 else None
    audit = read_json(root / "data/generation-v1" / (rung + "-audit.json"))
    if (audit["status"], audit["rung"], audit["chunk_size"], audit["corpus_sha256"]) != (
        "passed",
        rung,
        width,
        CORPUS_SHA,
    ):
        raise ValueError("The independent generation-audit receipt differs from this request")
    requested = [x[3] for x in exports_for_rung(root, rung, width)]
    if [r["path"] for r in audit["checked_exports"]] != [str(p.relative_to(root)) for p in requested]:
        raise ValueError("The audited export set differs from the registered generation intervals")
    expected = []
    for path, item in zip(requested, audit["checked_exports"]):
        receipt = path.with_name(path.name + "-generation-audit.json")
        if (
            corpus_sources.sha_file(receipt) != item["audit_sha256"]
            or corpus_sources.sha_file(path / "manifest.json") != item["manifest_sha256"]
        ):
            raise ValueError(f"Generation identity changed after its independent audit: {path}")
        expected.append(item["manifest_sha256"])
    if previous:
        expected.extend(
            v["manifest_sha256"] for v in read_json(previous / "manifest.json")["generation_exports"]
        )
    splits = ["train", "validation_selection"] + (["validation_calibration"] if rung == "full" else [])
    with (destination / (rung + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not output.exists():
            scratch = Path(
                os.environ.get("SLURM_TMPDIR") or os.environ.get("TMPDIR") or root / "data/scratch"
            )
            scratch.mkdir(parents=True, exist_ok=True)
            args = argparse.Namespace(
                cache=root / "data/raw",
                benchmarks=root / "benchmarks",
                corpus=root / "data/grouped-final",
                snapshot=root / "teacher-snapshot.json",
                output=output,
                speed_dir=root / "data/speed-v11-native",
                scratch=scratch,
                generation=requested,
                previous=previous,
                rung=rung,
                splits=splits,
                provisional_pilot=False,
            )
            screen_generated.screen(args)
        record = verify_screen(output, rung, splits, expected, previous)
        raw = RegeneratedRows(output / "train.jsonl", split="train", revision=TEACHER)
        try:
            selection = RegeneratedRows(
                output / "validation-selection.jsonl", split="validation_selection", revision=TEACHER
            )
            try:
                bound = checked_manifest(raw, selection)
                if raw.groups & selection.groups:
                    raise ValueError("Training and selection share a family")
                receipt = EligibleTrainingTurns(raw).receipt
                write_receipt(
                    destination / (rung + "-training-inputs.json"),
                    dict(
                        status="passed",
                        rung=rung,
                        target_revision=TEACHER,
                        screened_manifest_sha256=bound["manifest_sha256"],
                        training_eligibility=receipt,
                        selection_turns=len(selection),
                        file_sha256=record["files"],
                        generation_audit_sha256=corpus_sources.sha_file(
                            root / "data/generation-v1" / (rung + "-audit.json")
                        ),
                    ),
                )
            finally:
                selection.close()
        finally:
            raw.close()


def interrupt(signum, frame):
    # Python unwinds the frozen screen's temp-directory contexts before the worker retries.
    raise SystemExit(75)


def main():
    for signum in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(signum, interrupt)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("runtime", "audit", "screen"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--rung", choices=RUNGS)
    p.add_argument("--chunk-size", type=int, default=256)
    args = p.parse_args()
    if args.action == "runtime":
        prepare_dependencies(args.root)
    elif not args.rung or args.chunk_size < 1:
        p.error("A registered rung and positive chunk size are required")
    elif args.action == "audit":
        check_exports(args.root, args.rung, args.chunk_size)
    else:
        screen(args.root, args.rung, args.chunk_size)


if __name__ == "__main__":
    main()
