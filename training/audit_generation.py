"""Check stopping and output-cap semantics in an immutable Qwen generation export."""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

if __package__:
    from . import regenerate_turns
    from .corpus_sources import sha_file
    from .regenerated_rows import validate_turn
else:
    import regenerate_turns
    from corpus_sources import sha_file
    from regenerated_rows import validate_turn


REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
GENERATOR_SHA256 = "7cb2d93d8273c4110c6b57cd3e8b602184f290494fd7a4b64bb871727789c421"


def read_record(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def audit_export(directory, snapshot):
    manifest, manifest_sha = read_record(directory / "manifest.json")
    snap, snapshot_sha = read_record(snapshot)
    ident = manifest["identity"]
    model = Path(snap["path"])
    if (snap["model_id"] != "Qwen/Qwen3-8B" or snap["revision"] != REVISION or model.name != REVISION
            or ident["model_id"] != snap["model_id"] or ident["revision"] != REVISION
            or ident["policy"] != regenerate_turns.POLICY or ident["script_sha256"] != GENERATOR_SHA256
            or sha_file(Path(regenerate_turns.__file__)) != GENERATOR_SHA256
            or ident["runtime"]["vllm"].split("+")[0] != "0.25.1"):
        raise ValueError("Unexpected generation policy, model, revision, generator or runtime")
    if ident["split"] not in ("train", "validation_selection", "validation_calibration"):
        raise ValueError("This pre-final generation audit only accepts training and validation exports")
    keys = {"tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"}
    registered = {name: sha for name, sha in snap["verified_sha256"].items() if name in keys}
    if not (keys - {"chat_template.jinja"}).issubset(registered) or registered != ident["tokenizer_files"]:
        raise ValueError("Generation tokenizer files do not match verified snapshot assets")
    for name in registered.keys() | {"config.json"}:
        if sha_file(model / name) != snap["verified_sha256"][name]:
            raise ValueError(f"Changed teacher asset: {name}")
    primary_eos = json.loads((model / "config.json").read_bytes())["eos_token_id"]
    # vLLM's renderer supplies tokenizer.eos_token_id to its sampling parameters.
    tokenizer = json.loads((model / "tokenizer_config.json").read_bytes())
    eos = tokenizer["eos_token"]
    eos_text = eos["content"] if isinstance(eos, dict) else eos
    matching_eos = [int(key) for key, value in tokenizer["added_tokens_decoder"].items()
                    if value["content"] == eos_text]
    if matching_eos != [primary_eos]:
        raise ValueError("The pinned tokenizer and model disagree on primary EOS")
    stop_ids = json.loads((model / "generation_config.json").read_bytes())["eos_token_id"]
    stop_ids = [stop_ids] if isinstance(stop_ids, int) else stop_ids
    if primary_eos not in stop_ids or ident["stop_token_ids"] != stop_ids:
        raise ValueError("Export stop tokens disagree with the pinned model")
    counts = Counter()
    outputs = Counter()
    previous = (-1, -1)
    has_truncated_history = False
    for name, outcome in (("turns.jsonl", "generated"), ("skips.jsonl", "skipped")):
        digest = hashlib.sha256()
        with (directory / name).open("rb") as handle:
            for line in handle:
                digest.update(line)
                counts[outcome] += 1
                if outcome == "skipped":
                    continue
                row = validate_turn(json.loads(line), split=ident["split"], revision=REVISION)
                order = (row["conversation_index"], row["turn_index"])
                if order <= previous:
                    raise ValueError(f"Unexpected generated turn ordering: {row['id']}")
                if order[0] != previous[0]:
                    has_truncated_history = False
                previous = order
                policy = regenerate_turns.POLICY
                cap = min(policy["completion_limit"], policy["sequence_limit"] - len(row["prompt_ids"]))
                if (row["generation_config"] != {**policy, "max_tokens": cap, "stop_token_ids": stop_ids}
                        or row["seed"] != regenerate_turns.seed_for(row["conversation_id"], row["turn_index"])):
                    raise ValueError(f"Per-turn generation configuration or seed mismatch: {row['id']}")
                answer = row["completion_ids"]
                reason, stop = row["finish_reason"], row["stop_reason"]
                # The pinned scheduler appends each token and checks EOS/stops before either length limit.
                if len(answer) > cap or any(token in stop_ids for token in answer[:-1]):
                    raise ValueError(f"Output crosses a stopping boundary: {row['id']}")
                terminal = answer[-1]
                if reason == "stop":
                    expected_stop = None if terminal == primary_eos else terminal
                    if terminal not in stop_ids or stop != expected_stop or type(stop) is not type(expected_stop):
                        raise ValueError(f"Unexpected final token or stop reason: {row['id']}")
                elif reason == "length":
                    if len(answer) != cap or terminal in stop_ids or stop is not None:
                        raise ValueError(f"Invalid length-capped output: {row['id']}")
                else:
                    raise ValueError(f"Unexpected finish reason: {row['id']}")
                outputs[reason] += 1
                outputs["generated_after_prior_length_cap"] += int(has_truncated_history)
                outputs["one_token"] += int(len(answer) == 1)
                outputs["completion_tokens"] += len(answer)
                has_truncated_history |= reason == "length"
        if digest.hexdigest() != manifest["files"][name]:
            raise ValueError(f"Generation file checksum differs: {name}")
    if any(counts[k] != manifest["counts"][k] for k in ("generated", "skipped")):
        raise ValueError("Generation row counts differ from the immutable manifest")
    return dict(status="passed", audit_sha256=sha_file(Path(__file__)), target_revision=REVISION,
                generator_sha256=GENERATOR_SHA256, snapshot_sha256=snapshot_sha,
                generation_manifest_sha256=manifest_sha, files=manifest["files"], counts=manifest["counts"],
                split=ident["split"], primary_eos=primary_eos, stop_token_ids=stop_ids, output_counts=dict(outputs))


def publish(directory, snapshot):
    directory = directory.resolve()
    receipt = directory.with_name(directory.name + "-generation-audit.json")
    with receipt.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            result = audit_export(directory, snapshot)
        except Exception:
            receipt.unlink(missing_ok=True)
            raise
        encoded = json.dumps(result, sort_keys=True, indent=2) + "\n"
        if not receipt.exists() or receipt.read_text() != encoded:
            with tempfile.NamedTemporaryFile(mode="w", dir=receipt.parent, delete=False) as handle:
                temp = Path(handle.name)
                try:
                    handle.write(encoded)
                    handle.flush()
                    os.fsync(handle.fileno())
                    os.replace(temp, receipt)
                finally:
                    temp.unlink(missing_ok=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--generation", type=Path, action="append", required=True)
    args = parser.parse_args()
    for directory in args.generation:
        print(publish(directory, args.snapshot), flush=True)


if __name__ == "__main__":
    main()
