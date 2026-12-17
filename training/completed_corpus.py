"""Freeze completed Qwen conversations and prepare group-disjoint training and validation inputs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing, ExitStack
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile

from . import audit_generation, corpus_overlap, corpus_sources, corpus_speed, data_stages
from . import prepare_corpus, regenerate_turns, screen_generated as sg
from .regenerated_rows import RegeneratedRows
from .screened_inputs import checked_manifest
from .training_eligibility import EligibleTrainingTurns

RUNG = "local-round1"
TRAIN = "train"
VAL = "validation_selection"
SEED = 42
HASH = corpus_sources.sha_file
SCREEN_SHA = "d6fa606e128e07f05df25520fc35a5ea8f368adf82d4443fcfedafa6f9647206"


def write_json(path, data):
    path.write_bytes(sg.encode(data) + b"\n")


def completed_snapshot(source, directory, scratch):
    """Read a transactionally consistent image, then filter the private copy only."""
    with tempfile.TemporaryDirectory(dir=scratch) as temp:
        image = Path(temp) / "state.sqlite"
        with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True, timeout=60)) as src:
            with closing(sqlite3.connect(image)) as dest:
                src.backup(dest, pages=1024, sleep=0.05)
        image_sha = HASH(image)
        with closing(sqlite3.connect(image)) as db:
            identity_row = db.execute("SELECT value FROM identity WHERE key=1").fetchone()
            if not identity_row:
                raise ValueError(f"Unbound generation database: {source}")
            identity = json.loads(identity_row[0])
            finished = list(db.execute("SELECT idx,conversation FROM finished ORDER BY idx"))
            with db:
                unfinished_turns = db.execute(
                    "DELETE FROM turns WHERE NOT EXISTS (SELECT 1 FROM finished WHERE finished.idx=turns.idx)"
                ).rowcount
            manifest = regenerate_turns.publish(db, directory, identity) if finished else None
    return manifest, finished, dict(snapshot_sha256=image_sha, omitted_unfinished_turns=unfinished_turns)


def validate_qualification(directory, manifest):
    identity = manifest["identity"]
    if (identity["split"], identity["start_index"], identity["stop_index"], identity["num_shards"],
            identity["shard_index"], identity["stage"], identity["batch_size"], manifest["conversations"]) != (
            TRAIN, 0, 8, 1, 0, "pilot", 1, 8):
        raise ValueError(f"Unexpected original qualification generation: {directory}")


def freeze_sources(root, stage, scratch):
    exports = []
    records = []
    qual = root / "qualification/training-v2/generation"
    base = stage / "generation"
    base.mkdir()
    dest = base / "qualification"
    dest.mkdir()
    for filename in ("manifest.json", "turns.jsonl", "skips.jsonl"):
        shutil.copyfile(qual / filename, dest / filename)
    manifest, digest = sg.read_manifest(dest / "manifest.json")
    validate_qualification(qual, manifest)
    exports.append((dest, digest, None))
    records.append(dict(source=str(qual.relative_to(root)), export="generation/qualification",
                        manifest_sha256=digest, conversations=manifest["conversations"]))
    state_dir = root / "data/generation-v1"
    states = sorted(state_dir.rglob("*.sqlite"))
    if not states:
        raise ValueError(f"No generation databases found in {state_dir}")
    for state in states:
        name = state.relative_to(state_dir).with_suffix("")
        dest = base / "sqlite" / name
        manifest, finished, record = completed_snapshot(state, dest, scratch)
        record.update(source=str(state.relative_to(root)), conversations=len(finished))
        if manifest:
            identity = manifest["identity"]
            membership = dest / "finished.jsonl"
            with membership.open("wb") as stream:
                for idx, cid in finished:
                    stream.write(sg.encode([idx, cid]) + b"\n")
            digest = HASH(dest / "manifest.json")
            record.update(export=str(dest.relative_to(stage)), manifest_sha256=digest,
                          finished_ids_sha256=HASH(membership), split=identity["split"])
            exports.append((dest, digest, membership))
        records.append(record)
    return exports, records


def screening_context(root, corpus, first_generation):
    from transformers import AutoTokenizer

    if HASH(Path(sg.__file__)) != SCREEN_SHA:
        raise ValueError("Unexpected lexical screen version")
    modules = (corpus_overlap, corpus_sources, corpus_speed, prepare_corpus)
    sources = {Path(m.__file__).name: HASH(Path(m.__file__)) for m in modules}
    if sources != sg.PREPARATION_SOURCES or corpus["coverage_status"] != "registered-native-protocol":
        raise ValueError("Unexpected source-screen programs or corpus coverage")
    index, coverage = prepare_corpus.index_evaluations(root / "benchmarks", root / "data/raw", root / "data/speed-v11-native")
    speed = {item["name"]: item["rows"] for item in coverage if item["kind"] == "speed" and item["revision"] == corpus_speed.REVISION}
    if coverage != corpus["evaluation_coverage"] or speed != {n + ".jsonl": f[0] for n, f in corpus_speed.CONFIGS.items()}:
        raise ValueError("The source and completion screens require identical, complete benchmark coverage")
    snap = data_stages.read_json(root / "teacher-snapshot.json")
    model = Path(snap["path"])
    if snap["revision"] != data_stages.TEACHER or model.name != snap["revision"] or snap["model_id"] != "Qwen/Qwen3-8B":
        raise ValueError("Unexpected teacher snapshot")
    asset_names = {"tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"}
    actual_assets = {name: HASH(model / name) for name in asset_names if (model / name).is_file()}
    if actual_assets != {k: v for k, v in snap["verified_sha256"].items() if k in asset_names}:
        raise ValueError("Tokenizer files differ from the registered teacher")
    versions = {k: importlib.metadata.version(k) for k in ("vllm", "transformers", "torch")}
    identity = data_stages.read_json(first_generation / "manifest.json")["identity"]
    policy = sg.registered_policy(identity, snap["model_id"], data_stages.read_json(model / "generation_config.json")["eos_token_id"], versions)
    core = dict(format=sg.SCREEN_VERSION, generation_policy=policy, corpus_manifest_sha256=data_stages.CORPUS_SHA,
                target_revision=snap["revision"], tokenizer_files=actual_assets, transformers=versions["transformers"],
                tokenizers=importlib.metadata.version("tokenizers"), frozen_benchmark_inventory_sha256=hashlib.sha256(sg.encode(coverage)).hexdigest(),
                screening_sources=sources, screening_script_sha256=SCREEN_SHA)
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    return core, tokenizer, index


def check_shard_membership(db, original_split, membership, identity):
    if membership is None:
        # The immutable qualification file covers the complete contiguous interval [0, 8).
        expected = dict(db.execute("SELECT cid,ordinal FROM conversations WHERE split=? AND ordinal<8", (TRAIN,)))
    else:
        expected = {}
        with membership.open() as stream:
            for line in stream:
                idx, cid = json.loads(line)
                expected[cid] = idx
    actual = dict(db.execute("SELECT c.cid,c.ordinal FROM shard_seen s JOIN conversations c ON c.cid=s.cid WHERE c.split=?", (original_split,)))
    if actual != expected:
        raise ValueError(f"Finished IDs or original ordinals differ for {original_split} at {identity['start_index']}")
    db.executemany("INSERT OR IGNORE INTO frozen VALUES (?)", ((cid,) for cid in expected))


def screen_completed(root, stage, output, scratch, exports, records, corpus):
    raw = stage / "original-screen"
    raw.mkdir()
    manifests = [data_stages.read_json(path / "manifest.json") for path, _, _ in exports]
    present = {m["identity"]["split"] for m in manifests}
    if present != {TRAIN, VAL}:
        raise ValueError(f"Unexpected or insufficient source splits: {sorted(present)}")
    splits = [s for s in sg.SPLITS if s in present]
    # Register the largest original train file actually referenced by these state images.
    source_rungs = {corpus["files"][f"train-{r}.jsonl"]: i for i, r in enumerate(sg.RUNGS)}
    rung = sg.RUNGS[max(source_rungs[m["identity"]["source_sha256"]] for m in manifests if m["identity"]["split"] == TRAIN)]
    for (path, _, _), record in zip(exports, (r for r in records if r.get("export"))):
        receipt = audit_generation.publish(path, root / "teacher-snapshot.json")
        record["generation_audit_sha256"] = HASH(receipt)
    core, tokenizer, index = screening_context(root, corpus, exports[0][0])
    scanned = []
    with closing(sqlite3.connect(scratch / "screen.sqlite")) as db:
        sg.create_tables(db)
        sg.register_corpus(db, root / "data/grouped-final", corpus, rung, splits)
        db.execute("CREATE TABLE frozen(cid TEXT PRIMARY KEY) WITHOUT ROWID")
        for (path, digest, membership), manifest in zip(exports, manifests):
            identity = manifest["identity"]
            result = sg.scan_export(db, path, digest, core, corpus, rung, splits, tokenizer, index, core["transformers"])
            check_shard_membership(db, identity["split"], membership, identity)
            result["directory"] = str(output / path.relative_to(stage))
            scanned.append(result)
        db.execute("DELETE FROM conversations WHERE cid NOT IN (SELECT cid FROM frozen)")
        stats = sg.emit(db, raw, splits)
    report = dict(core=core, rung=RUNG, coverage_status=corpus["coverage_status"], splits=splits, generation_exports=scanned,
                  previous_manifest_sha256=None, totals=stats, files={p.name: HASH(p) for p in sorted(raw.iterdir())})
    write_json(raw / "manifest.json", report)
    return report


def group_inventory(raw, report):
    """Count surviving conversations once even when a conversation has multiple assistant turns."""
    groups = {}
    seen = {}
    for split in report["splits"]:
        name = sg.SPLITS[split] + ".jsonl"
        for line in sg.checked_lines(raw / name, report["files"][name]):
            row = json.loads(line)
            cid, group, src = row["conversation_id"], row["group_id"], row["source"]
            identity = (group, src, split)
            if row["split"] != split or seen.setdefault(cid, identity) != identity:
                raise ValueError(f"Conflicting original conversation identity: {cid}")
            if group not in groups:
                groups[group] = (split, Counter())
            if groups[group][0] != split:
                raise ValueError(f"Original group spans multiple splits: {group}")
    for group, src, _ in seen.values():
        groups[group][1][src] += 1
    return groups


def group_assignment(groups, seed=SEED):
    totals = Counter()
    for _, sources in groups.values():
        totals.update(sources)
    overall = sum(totals.values())
    if overall < 2:
        raise ValueError("The corpus needs at least two surviving conversations")
    target = max(1, min(overall - 1, (overall + 5) // 10))
    candidates = [(g, sources) for g, (split, sources) in groups.items() if split != TRAIN]
    if not candidates:
        raise ValueError("No unexposed groups are available for validation")
    # Stable seeded ordering avoids dependency on database order or Python hash randomization.
    candidates.sort(key=lambda pair: hashlib.sha256(sg.encode([seed, pair[0]])).digest())
    selected = set()
    selected_sources = Counter()
    remaining = target
    for group, sources in candidates:
        size = sum(sources.values())
        # Compare absolute deviations in tenths of conversations to avoid fractional tie-breaking.
        improvement = sum(abs(totals[src] - 10 * selected_sources[src]) -
                          abs(totals[src] - 10 * (selected_sources[src] + count))
                          for src, count in sources.items())
        if improvement > 0 and abs(remaining - size) < abs(remaining):
            selected.add(group)
            selected_sources.update(sources)
            remaining -= size
    # Sources represented only in old training can leave unused quota. Fill from whole candidate groups.
    for group, sources in candidates:
        if remaining <= 0:
            break
        size = sum(sources.values())
        if group not in selected and abs(remaining - size) < remaining:
            selected.add(group)
            remaining -= size
    if not selected:
        best = min(candidates, key=lambda pair: abs(sum(pair[1].values()) - target))
        selected.add(best[0])
    if len(selected) == len(groups):
        raise ValueError("No surviving group remains available for training")
    return {group: VAL if group in selected else TRAIN for group in groups}, target


def derive(stage, raw_report):
    raw = stage / "original-screen"
    groups = group_inventory(raw, raw_report)
    assignment, target = group_assignment(groups)
    with (stage / "group-assignments.jsonl").open("wb") as stream:
        for group in sorted(groups):
            original, counts = groups[group]
            stream.write(sg.encode(dict(group_id=group, split=assignment[group], original_split=original,
                                        surviving_conversations_by_source=counts)) + b"\n")
    stats = {split: Counter() for split in (TRAIN, VAL)}
    for group, (original, sources) in groups.items():
        split = assignment[group]
        if original == TRAIN and split != TRAIN:
            raise ValueError("An original training group entered validation")
        stats[split]["surviving_groups"] += 1
        stats[split]["surviving_conversations"] += sum(sources.values())
    with ExitStack() as stack:
        writers = {split: stack.enter_context((stage / (sg.SPLITS[split] + ".jsonl")).open("wb")) for split in stats}
        for original in raw_report["splits"]:
            name = sg.SPLITS[original] + ".jsonl"
            for line in sg.checked_lines(raw / name, raw_report["files"][name]):
                row = json.loads(line)
                split = assignment[row["group_id"]]
                row.update(original_split=original, split=split, original_turn_sha256=hashlib.sha256(line).hexdigest())
                writers[split].write(sg.encode(row) + b"\n")
                stats[split]["surviving_turns"] += 1
                stats[split]["completion_tokens"] += len(row["completion_ids"])
                stats[split]["prompt_tokens"] += len(row["prompt_ids"])
    report = dict(core=raw_report["core"], generation_exports=raw_report["generation_exports"],
                  splits=[TRAIN, VAL], coverage_status=raw_report["coverage_status"], rung=RUNG, totals=stats,
                  files={p.name: HASH(p) for p in sorted(stage.iterdir()) if p.is_file()},
                  original_screen_manifest_sha256=HASH(raw / "manifest.json"), builder_sha256=HASH(Path(__file__)),
                  assignment=dict(seed=SEED, validation_ratio=0.1, unit="surviving conversation",
                                  target_validation_conversations=target, group_membership_file="group-assignments.jsonl",
                                  protect_original_train_groups=True, preserve_assigned_group_for_future_members=True))
    write_json(stage / "manifest.json", report)
    return report


def training_receipt(directory, report):
    with ExitStack() as stack:
        train, validation = [
            stack.enter_context(closing(RegeneratedRows(directory / (sg.SPLITS[split] + ".jsonl"),
                                                        split=split, revision=data_stages.TEACHER)))
            for split in (TRAIN, VAL)
        ]
        bound = checked_manifest(train, validation)
        if train.groups & validation.groups or bound["rung"] != RUNG:
            raise ValueError("Inconsistent derived split membership or rung")
        return dict(status="passed", rung=RUNG, target_revision=data_stages.TEACHER,
                    screened_manifest_sha256=bound["manifest_sha256"], training_eligibility=EligibleTrainingTurns(train).receipt,
                    selection_turns=len(validation), file_sha256=report["files"],
                    generation_audit_sha256=report["files"]["source-inventory.json"])


def checked_file(path, expected):
    if HASH(path) != expected:
        raise ValueError(f"Frozen corpus checksum differs: {path}")


def verify_lineage(output, report):
    for name, checksum in report["files"].items():
        if Path(name).name != name:
            raise ValueError(f"Invalid derived file name: {name}")
        checked_file(output / name, checksum)
    raw = output / "original-screen"
    checked_file(raw / "manifest.json", report["original_screen_manifest_sha256"])
    original = data_stages.read_json(raw / "manifest.json")
    if (original["splits"] != [TRAIN, VAL] or original["core"] != report["core"]
            or original["generation_exports"] != report["generation_exports"]):
        raise ValueError("The original screen and derived corpus provenance disagree")
    for name, checksum in original["files"].items():
        if Path(name).name != name:
            raise ValueError(f"Invalid original screen file name: {name}")
        checked_file(raw / name, checksum)
    inventory = data_stages.read_json(output / "source-inventory.json")
    expected = {}
    for source in inventory["sources"]:
        if "export" not in source:
            if source["conversations"] != 0:
                raise ValueError("Missing export for a completed source")
            continue
        directory = (output / source["export"]).resolve()
        if not directory.is_relative_to(output / "generation") or str(directory) in expected:
            raise ValueError(f"Invalid or duplicate generation export: {directory}")
        digest = source["manifest_sha256"]
        checked_file(directory / "manifest.json", digest)
        manifest = data_stages.read_json(directory / "manifest.json")
        if (set(manifest["files"]) != {"turns.jsonl", "skips.jsonl"} or manifest["identity"]["split"] not in (TRAIN, VAL)
                or source["conversations"] != manifest["conversations"]):
            raise ValueError(f"Generation source inventory disagrees with the frozen export: {directory}")
        expected[str(directory)] = digest
        for name, checksum in manifest["files"].items():
            checked_file(directory / name, checksum)
        if "finished_ids_sha256" in source:
            checked_file(directory / "finished.jsonl", source["finished_ids_sha256"])
        audit_file = directory.with_name(directory.name + "-generation-audit.json")
        checked_file(audit_file, source["generation_audit_sha256"])
        audit = data_stages.read_json(audit_file)
        if (audit["status"] != "passed" or audit["generation_manifest_sha256"] != digest
                or audit["files"] != manifest["files"] or audit["counts"] != manifest["counts"]
                or audit["split"] != manifest["identity"]["split"]):
            raise ValueError(f"Stopping audit belongs to a different generation export: {directory}")
    claimed = report["generation_exports"]
    if len(expected) != len(claimed) or expected != {entry["directory"]: entry["manifest_sha256"] for entry in claimed}:
        raise ValueError("Source inventory and screened export list disagree")


def build(root, output):
    root, output = root.resolve(), output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    external_receipt = output.with_name(output.name + "-training-inputs.json")
    with output.with_name(output.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.exists():
            # Recovery handles a process exit after the atomic directory rename and before receipt publication.
            report = data_stages.read_json(output / "manifest.json")
            receipt = data_stages.read_json(output / "training-inputs.json")
            if external_receipt.exists() and data_stages.read_json(external_receipt) != receipt:
                raise ValueError(f"Conflicting external training receipt: {external_receipt}")
            if (report["rung"] != RUNG or report["core"]["corpus_manifest_sha256"] != data_stages.CORPUS_SHA
                    or HASH(output / "manifest.json") != receipt["screened_manifest_sha256"]
                    or receipt != training_receipt(output, report)):
                raise ValueError(f"Existing immutable output differs: {output}")
            verify_lineage(output, report)
        else:
            if external_receipt.exists():
                raise ValueError(f"External training receipt exists without its corpus: {external_receipt}")
            corpus = data_stages.verify_corpus(root)
            data_stages.load_dependencies(root)
            scratch_root = Path(os.environ.get("SLURM_TMPDIR") or os.environ.get("TMPDIR") or root / "data/scratch")
            scratch_root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=scratch_root) as tmp, tempfile.TemporaryDirectory(dir=output.parent) as publish:
                stage = Path(publish) / "corpus"
                stage.mkdir()
                exports, sources = freeze_sources(root, stage, Path(tmp))
                raw = screen_completed(root, stage, output, Path(tmp), exports, sources, corpus)
                write_json(stage / "source-inventory.json", dict(sources=sources, corpus_manifest_sha256=data_stages.CORPUS_SHA))
                report = derive(stage, raw)
                receipt = training_receipt(stage, report)
                write_json(stage / "training-inputs.json", receipt)
                stage.rename(output)
        if not external_receipt.exists():
            data_stages.write_receipt(external_receipt, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    receipt = build(args.root, args.output or args.root / "data/local-round1")
    print(json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
