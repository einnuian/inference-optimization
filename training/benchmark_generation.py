"""Benchmark fixed and continuously replenished Qwen generation on a shared training panel."""

import argparse
from collections import Counter
import fcntl
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import re
import signal
import sqlite3
import threading
import time

from . import audit_generation, data_stages, regenerate_turns as original, rolling_generation
from .cluster.bootstrap_teacher import verify_snapshot
from .regenerated_rows import validate_turn

ARMS = {"fixed16": 16, "rolling16": 16, "rolling32": 32}
PANEL_SIZE = 256


def read_panel(source, start_index, panel_path=None):
    expected = None if panel_path is None else json.loads(panel_path.read_bytes())
    if expected is not None:
        if not isinstance(expected, list) or len(expected) != PANEL_SIZE:
            raise ValueError("An explicit panel must contain 256 [original index, conversation ID] pairs.")
        if any(not isinstance(v, list) or len(v) != 2 or type(v[0]) is not int or v[0] < 0
               or not isinstance(v[1], str) for v in expected):
            raise ValueError("Invalid panel member.")
        if any(a[0] >= b[0] for a, b in zip(expected, expected[1:])):
            raise ValueError("Panel indices must increase in original source order.")
    selected = []
    seen = set()
    with source.open("rb") as stream:
        for idx, line in enumerate(stream):
            target = start_index + len(selected) if expected is None else expected[len(selected)][0]
            if idx < target:
                continue
            row = json.loads(line)
            cid = row["conversation_id"]
            if (row["id"] != cid or row["split"] != "train" or cid in seen
                    or (expected is not None and expected[len(selected)] != [idx, cid])):
                raise ValueError(f"Unexpected training panel member at original index {idx}.")
            seen.add(cid)
            selected.append((idx, row))
            if len(selected) == PANEL_SIZE:
                break
    if len(selected) != PANEL_SIZE:
        raise ValueError("The registered input does not contain the complete training panel.")
    return selected


def fixed_generation(db, rows, teacher, revision, width, stopping):
    batch = []
    for idx, row in rows:
        if stopping():
            return False
        done = db.execute("SELECT conversation FROM finished WHERE idx=?", (idx,)).fetchone()
        if done:
            if done[0] != row["conversation_id"]:
                raise ValueError(f"Resume conversation mismatch at row {idx}.")
            continue
        batch.append((idx, row))
        if len(batch) == width:
            if not original.generate_batch(db, batch, teacher, revision, stopping):
                return False
            batch = []
    return original.generate_batch(db, batch, teacher, revision, stopping)


class DeviceMemory:
    """Sample device-wide CUDA memory, including the vLLM worker process."""

    def __init__(self, torch):
        self.torch = torch
        self.peak = 0
        self.samples = 0
        self.error = None
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.poll, daemon=True)

    def sample(self):
        free, total = self.torch.cuda.mem_get_info(0)
        self.peak = max(self.peak, total - free)
        self.samples += 1

    def poll(self):
        try:
            while not self.done.wait(1):
                self.sample()
        except Exception as error:
            self.error = error

    def __enter__(self):
        self.sample()
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.done.set()
        self.thread.join()
        self.sample()
        if self.error and exc is None:
            raise self.error


def record_stats(db, teacher, revision):
    import zlib

    counts = Counter()
    for (payload,) in db.execute("SELECT data FROM turns WHERE outcome='generated'"):
        row = validate_turn(json.loads(zlib.decompress(payload)), split="train", revision=revision)
        ids, answer = row["prompt_ids"], row["completion_ids"]
        cap = min(original.POLICY["completion_limit"], original.POLICY["sequence_limit"] - len(ids))
        rolling_generation.check_stop(answer, row["finish_reason"], row["stop_reason"], cap,
                                      teacher.stop_ids, teacher.tokenizer.eos_token_id)
        if (row["generation_config"] != {**original.POLICY, "max_tokens": cap, "stop_token_ids": teacher.stop_ids}
                or row["seed"] != original.seed_for(row["conversation_id"], row["turn_index"])):
            raise ValueError(f"Unexpected sampling policy at {row['id']}.")
        counts["generated_turns"] += 1
        counts["prompt_tokens"] += len(ids)
        counts["completion_tokens"] += len(answer)
        counts[row["finish_reason"] + "_turns"] += 1
    counts["skipped_turns"] = db.execute("SELECT count(*) FROM turns WHERE outcome='skipped'").fetchone()[0]
    counts["finished_conversations"] = db.execute("SELECT count(*) FROM finished").fetchone()[0]
    return {name: counts[name] for name in ("generated_turns", "skipped_turns", "finished_conversations",
                                            "prompt_tokens", "completion_tokens", "stop_turns", "length_turns")}


def run_arm(args, directory):
    import torch

    wall_start = time.monotonic()
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGUSR1, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    manifest = args.root / "data/grouped-final/manifest.json"
    data_stages.verify_corpus(args.root)
    source = manifest.with_name("train-10k.jsonl")
    corpus = original.verify_corpus(source, manifest, "pilot", "train")
    panel = read_panel(source, args.start_index, args.panel)
    members = [[idx, row["conversation_id"]] for idx, row in panel]
    snapshot_path = args.root / "teacher-snapshot.json"
    snapshot = json.loads(snapshot_path.read_bytes())
    revision, model = snapshot["revision"], Path(snapshot["path"])
    if (snapshot["model_id"] != "Qwen/Qwen3-8B" or revision != audit_generation.REVISION
            or original.sha_file(Path(original.__file__)) != audit_generation.GENERATOR_SHA256):
        raise ValueError("The source generator and Qwen snapshot must match the frozen study.")
    if verify_snapshot(model, snapshot) != snapshot["verified_sha256"]:
        raise ValueError("Frozen teacher asset hashes differ from the snapshot receipt.")
    stops = json.loads((model / "generation_config.json").read_bytes())["eos_token_id"]
    stops = stops if isinstance(stops, list) else [stops]
    runtime = {name: metadata.version(name) for name in ("vllm", "transformers", "torch")}
    if runtime["vllm"].split("+")[0] != "0.25.1" or runtime["torch"].split("+")[0] != "2.11.0":
        raise ValueError(f"Expected vLLM 0.25.1 and PyTorch 2.11.0, found {runtime}.")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("Benchmark each arm on one visible BF16 GPU.")
    props = torch.cuda.get_device_properties(0)
    device = dict(name=props.name, uuid=str(props.uuid), total_bytes=props.total_memory,
                  capability=list(torch.cuda.get_device_capability(0)), cuda=torch.version.cuda)
    identity = dict(purpose="isolated-generation-benchmark", model_id=snapshot["model_id"], revision=revision,
                    split="train", source=source.name, **corpus, panel=members, policy=original.POLICY,
                    snapshot_sha256=original.sha_file(snapshot_path), stop_token_ids=stops, runtime=runtime, device=device,
                    environment={k: os.environ.get(k) for k in ("VLLM_USE_V1", "VLLM_ATTENTION_BACKEND",
                                 "VLLM_BATCH_INVARIANT", "VLLM_USE_FLASHINFER_SAMPLER",
                                 "VLLM_WORKER_MULTIPROC_METHOD", "CUBLAS_WORKSPACE_CONFIG")},
                    generator_sha256=audit_generation.GENERATOR_SHA256,
                    rolling_sha256=original.sha_file(Path(rolling_generation.__file__)),
                    benchmark_sha256=original.sha_file(Path(__file__)),
                    arm=args.arm, batch_size=ARMS[args.arm])
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / "run.lock").open("a") as lock, sqlite3.connect(directory / "state.sqlite") as db:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original.bind(db, identity)
        result_path = directory / "result.json"
        if result_path.exists():
            result = json.loads(result_path.read_bytes())
            if result["manifest_sha256"] != original.sha_file(directory / "export/manifest.json"):
                raise ValueError("The benchmark manifest changed.")
            return 0
        attempt = directory / "attempt.json"
        fresh = not attempt.exists() and not db.execute("SELECT 1 FROM turns LIMIT 1").fetchone()
        data_stages.write_receipt(attempt, {"fresh": fresh, "started_at": time.time(), "status": "running"})
        if stop.is_set():
            data_stages.write_receipt(attempt, {"status": "interrupted-before-engine-start"})
            return 75
        engine_start = time.monotonic()
        cls = original.VllmTeacher if args.arm == "fixed16" else rolling_generation.RollingTeacher
        teacher = cls(str(model), ARMS[args.arm])
        teacher.stop_ids = stops
        if teacher.tokenizer.eos_token_id != json.loads((model / "config.json").read_bytes())["eos_token_id"]:
            raise ValueError("Model and tokenizer primary EOS differ.")
        engine_seconds = time.monotonic() - engine_start
        runner = fixed_generation if args.arm == "fixed16" else rolling_generation.run_rolling
        with DeviceMemory(torch) as memory:
            start = time.monotonic()
            complete = runner(db, panel, teacher, revision, ARMS[args.arm], stop.is_set)
            seconds = time.monotonic() - start
        counts = record_stats(db, teacher, revision)
        result = dict(arm=args.arm, counts=counts, uninterrupted_fresh_run=fresh, generation_seconds=seconds,
                      engine_startup_seconds=engine_seconds, peak_sampled_device_bytes=memory.peak,
                      memory_samples=memory.samples, device=device, runtime=runtime)
        if not complete:
            data_stages.write_receipt(attempt, {**result, "status": "interrupted"})
            return 75
        actual = [list(value) for value in db.execute("SELECT idx,conversation FROM finished ORDER BY idx")]
        if actual != members:
            raise ValueError("The completed conversation identities differ from the frozen panel.")
        original.publish(db, directory / "export", identity)
        result.update(manifest_sha256=original.sha_file(directory / "export/manifest.json"),
                      arm_wall_seconds=time.monotonic() - wall_start)
        if fresh:
            for key in ("completion_tokens", "generated_turns", "finished_conversations"):
                result[key + "_per_second"] = counts[key] / seconds
        data_stages.write_receipt(result_path, result)
        data_stages.write_receipt(attempt, {"status": "complete", "uninterrupted_fresh_run": fresh})
        print(original.dump(result), flush=True)
    return 0


def signatures(directory):
    export = directory / "export"
    manifest = json.loads((export / "manifest.json").read_bytes())
    result = json.loads((directory / "result.json").read_bytes())
    if (result["manifest_sha256"] != original.sha_file(export / "manifest.json")
            or manifest["conversations"] != PANEL_SIZE or result["counts"]["finished_conversations"] != PANEL_SIZE):
        raise ValueError("The benchmark result does not match a complete export.")
    records = {}
    for name in ("turns.jsonl", "skips.jsonl"):
        digest = hashlib.sha256()
        with (export / name).open("rb") as stream:
            for line in stream:
                digest.update(line)
                row = json.loads(line)
                key = row["conversation_id"], row.get("turn_index", -1)
                if key in records:
                    raise ValueError(f"Repeated benchmark turn {key}.")
                if name == "turns.jsonl":
                    prefix = row.pop("prompt_ids")
                    answer = row.pop("completion_ids")
                    row.pop("assistant_loss_mask")  # record_stats checks the full mask against both lengths.
                    finish = (row.pop("finish_reason"), row.pop("stop_reason"))
                    # The context may set a different cap after a previous completion diverges.
                    cap = row["generation_config"].pop("max_tokens")
                    records[key] = ("generated", hash_value(prefix), hash_value(answer), finish, cap, hash_value(row))
                else:
                    records[key] = ("skipped", hash_value(row))
        if digest.hexdigest() != manifest["files"][name]:
            raise ValueError(f"Changed benchmark export {name}.")
    return manifest["identity"], result, records


def hash_value(value):
    return hashlib.sha256(original.dump(value).encode()).hexdigest()


def compare_records(baseline, candidate):
    counts = Counter()
    structural_failures = Counter()
    examples = {}
    changed_conversations = set()
    changed_histories = set()
    for key in sorted(baseline.keys() | candidate.keys()):
        a, b = baseline.get(key), candidate.get(key)
        if a == b:
            continue
        cid = key[0]
        differences = []
        if a is None or b is None:
            differences.append("missing_slot")
            structural_failures["missing_slot"] += 1
        elif a[0] != b[0]:
            differences.append("slot_outcome")
            if cid not in changed_histories:
                structural_failures["slot_outcome_without_prior_history_change"] += 1
            changed_histories.add(cid)
        elif a[0] == "skipped":
            differences.append("skip_detail")
            if cid not in changed_histories:
                structural_failures["skip_detail_without_prior_history_change"] += 1
        else:
            if a[1] != b[1]:
                if cid in changed_histories:
                    differences.append("prompt_after_prior_difference")
                else:
                    differences.append("unexplained_prompt")
                    structural_failures["unexplained_prompt"] += 1
            if a[2] != b[2]:
                differences.append("completion_at_same_prompt" if a[1] == b[1] else "completion_at_different_prompt")
                changed_histories.add(cid)
            if a[3] != b[3]:
                differences.append("terminal_reason")
                if a[2] == b[2]:
                    structural_failures["terminal_reason_at_same_completion"] += 1
            if a[4] != b[4]:
                differences.append("completion_cap")
                if a[1] == b[1]:
                    structural_failures["cap_at_same_prompt"] += 1
            if a[5] != b[5]:
                differences.append("identity_or_policy")
                structural_failures["identity_or_policy"] += 1
        for field in differences:
            counts[field] += 1
            if len(examples.setdefault(field, [])) < 5:
                examples[field].append(key)
        counts["different_turn_records"] += 1
        changed_conversations.add(cid)
    return dict(exact_turn_records=not counts, different_conversations=len(changed_conversations),
                structural_checks_passed=not structural_failures, structural_failure_counts=dict(structural_failures),
                difference_counts=dict(counts), example_conversation_and_turn=examples)


def compare(directory):
    baseline_identity, baseline, reference = signatures(directory / "fixed16")
    comparisons = {}
    arms = {"fixed16": baseline}
    def controls(identity):
        return {k: v for k, v in identity.items() if k not in ("arm", "batch_size")}

    for arm in ("rolling16", "rolling32"):
        identity, result, records = signatures(directory / arm)
        if (identity["arm"] != arm or baseline_identity["arm"] != "fixed16"
                or identity["batch_size"] != ARMS[arm] or baseline_identity["batch_size"] != 16
                or controls(identity) != controls(baseline_identity)):
            raise ValueError("Benchmark arms differ in hardware, panel, model, source, runtime or policy.")
        diff = compare_records(reference, records)
        if not diff["structural_checks_passed"]:
            diff["timing_status"] = "structural_comparison_failed"
        elif not (baseline["uninterrupted_fresh_run"] and result["uninterrupted_fresh_run"]):
            diff["timing_status"] = "resumed_run"
        else:
            diff["timing_status"] = "fresh_validated_runs"
            diff["generation_wall_speedup"] = baseline["generation_seconds"] / result["generation_seconds"]
            if baseline["completion_tokens_per_second"] > 0:
                diff["completion_throughput_ratio"] = (result["completion_tokens_per_second"]
                                                       / baseline["completion_tokens_per_second"])
        comparisons[arm] = diff
        arms[arm] = result
    report = dict(arms=arms, comparisons_to_fixed16=comparisons, panel_sha256=hash_value(baseline_identity["panel"]))
    data_stages.write_receipt(directory / "comparison.json", report)
    print(original.dump(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Study root containing data and teacher-snapshot.json.")
    parser.add_argument("--trial", required=True, help="A new trial name for each three-arm comparison.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--arm", choices=ARMS)
    group.add_argument("--compare", action="store_true")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--start-index", type=int, default=8)
    selection.add_argument("--panel", type=Path, help="JSON array of 256 [original index, conversation ID] pairs.")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", args.trial) or args.start_index < 0:
        parser.error("Use a short alphanumeric trial name and a nonnegative starting index.")
    directory = args.root / "qualification/generation-throughput" / args.trial
    if args.compare:
        compare(directory)
        return 0
    return run_arm(args, directory / args.arm)


if __name__ == "__main__":
    raise SystemExit(main())
