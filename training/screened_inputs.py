"""Check that a trainer reads the immutable train and selection files from the same screen."""
import hashlib
import json


def checked_manifest(train, selection):
    directory = train.path.resolve().parent
    if selection is None or selection.path.resolve().parent != directory:
        raise ValueError("Study data must come from one screened export")
    raw = (directory / "manifest.json").read_bytes()
    report = json.loads(raw)
    core = report["core"]
    if (core.get("format") != 1 or core.get("target_revision") != train.revision
            or not core.get("frozen_benchmark_inventory_sha256") or not core.get("generation_policy")
            or not report.get("generation_exports")):
        raise ValueError("Incomplete post-generation screening manifest")
    if report.get("coverage_status") != "registered-native-protocol":
        raise ValueError("Study training requires the complete registered benchmark coverage")
    for rows, name in ((train, "train.jsonl"), (selection, "validation-selection.jsonl")):
        if (rows.path.name != name or rows.split not in report["splits"]
                or report["files"].get(name) != rows.sha256
                or report["totals"][rows.split]["surviving_turns"] != len(rows)):
            raise ValueError(f"Screened export identity mismatch: {name}")
    return {"manifest_sha256": hashlib.sha256(raw).hexdigest(), "rung": report["rung"]}
