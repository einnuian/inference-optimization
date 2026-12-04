"""Pin, acquire, and qualify the frozen teacher on an allocated GPU."""
import argparse
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import time
import tempfile


def write_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        json.dump(value, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


REQUIRED = {"config.json", "generation_config.json", "tokenizer_config.json",
            "tokenizer.json", "model.safetensors.index.json"}
OPTIONAL = {"chat_template.jinja", "merges.txt", "vocab.json", "special_tokens_map.json",
            "added_tokens.json", "tokenizer.model"}


def hub_pin(hub, model_id, revision=None):
    info = hub.model_info(model_id, revision=revision, files_metadata=True)
    if not re.fullmatch("[a-f0-9]{40}", info.sha) or (revision is not None and info.sha != revision):
        raise ValueError("The Hub returned an unexpected teacher revision")
    files = []
    for item in info.siblings:
        lfs = getattr(item, "lfs", None)
        sha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        files.append({"name": item.rfilename, "size": item.size, "sha256": sha,
                      "blob_id": getattr(item, "blob_id", None)})
    return {"model_id": model_id, "revision": info.sha, "resolved_at": time.time(), "files": files}


def verify_snapshot(snapshot, pin):
    root = Path(snapshot)
    if root.name != pin["revision"]:
        raise RuntimeError("Snapshot directory does not match the pinned teacher revision")
    published = {v["name"]: v for v in pin["files"]}
    missing = REQUIRED - set(published)
    if missing:
        raise RuntimeError(f"Pin is missing required Qwen assets: {sorted(missing)}")
    selected = REQUIRED | (OPTIONAL & set(published))
    shards = {name for name in published if "/" not in name and name.endswith(".safetensors")}
    if not shards:
        raise RuntimeError("The pin identifies no Qwen weight shards")
    actual = {}
    for name in sorted(selected | shards):
        path = root / name
        spec = published[name]
        if not path.is_file():
            raise RuntimeError(f"Missing pinned asset: {name}")
        size = path.stat().st_size
        if size <= 0 or size != spec["size"]:
            raise RuntimeError(f"Pinned asset size mismatch: {name}")
        sha = hashlib.sha256()
        blob = hashlib.sha1(f"blob {size}\0".encode())
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                sha.update(chunk)
                if not spec.get("sha256"):
                    blob.update(chunk)
        expected = spec.get("sha256")
        if name in shards and not expected:
            raise RuntimeError(f"Weight file lacks an expected SHA256: {name}")
        if (sha.hexdigest() != expected if expected else blob.hexdigest() != spec.get("blob_id")):
            raise RuntimeError(f"Snapshot digest mismatch: {name}")
        actual[name] = sha.hexdigest()
    index = json.loads((root / "model.safetensors.index.json").read_text())
    mapped = index.get("weight_map")
    if not isinstance(mapped, dict) or not mapped or set(mapped.values()) != shards:
        raise RuntimeError("Weight index and verified shards differ")
    config = json.loads((root / "config.json").read_text())
    tokenizer = json.loads((root / "tokenizer.json").read_text())
    token_config = json.loads((root / "tokenizer_config.json").read_text())
    generation = json.loads((root / "generation_config.json").read_text())
    if config.get("model_type") != "qwen3" or not tokenizer.get("model", {}).get("vocab"):
        raise RuntimeError("Snapshot must contain a Qwen3 configuration and tokenizer vocabulary")
    template = token_config.get("chat_template")
    if not template and "chat_template.jinja" not in actual:
        raise RuntimeError("Snapshot lacks the tokenizer chat template")
    eos = generation.get("eos_token_id")
    eos = [eos] if isinstance(eos, int) else eos
    if not isinstance(eos, list) or not eos or not all(type(i) is int and 0 <= i < config["vocab_size"] for i in eos):
        raise RuntimeError("Generation configuration lacks valid EOS token IDs")
    return actual


def acquire(root, model_id, hub, download):
    pin_path = root / "teacher-pin.json"
    snapshot_path = root / "teacher-snapshot.json"
    acquisition_path = root / "teacher-acquisition.json"

    def revoke():
        for path in (acquisition_path, snapshot_path):
            path.unlink(missing_ok=True)

    def complete_pin(record):
        if not record or not all(k in record for k in ("model_id","revision","files","resolved_at")):
            return False
        assets = {f["name"]: f for f in record["files"]}
        shards = {name for name in assets if "/" not in name and name.endswith(".safetensors")}
        if not shards or not REQUIRED.issubset(assets):
            return False
        for name in REQUIRED | (OPTIONAL & set(assets)) | shards:
            item = assets[name]
            sha = item.get("sha256") or ""
            git = item.get("blob_id") or ""
            if sha:
                if not re.fullmatch("[0-9a-f]{64}", sha):
                    return False
            elif name in shards or not re.fullmatch("[0-9a-f]{40}", git):
                return False
        return True

    # The lock covers pin migration, full local byte verification, and readiness repair.
    with (root / "teacher-pin.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            snapshot_record = json.loads(snapshot_path.read_text()) if snapshot_path.exists() else {}
            acquisition = json.loads(acquisition_path.read_text()) if acquisition_path.exists() else {}
            pin = json.loads(pin_path.read_text()) if pin_path.exists() else None
            records = [record for record in (snapshot_record, acquisition, pin) if record is not None]
            revisions = {record["revision"] for record in records if record}
            if (len(revisions) > 1 or any(not re.fullmatch("[a-f0-9]{40}", r) for r in revisions)
                    or any(record.get("model_id", model_id) != model_id for record in records)):
                raise RuntimeError("Published teacher records disagree on the frozen model or revision")
            cached = snapshot_record.get("path") or acquisition.get("snapshot")
            if cached and acquisition.get("snapshot", cached) != cached:
                raise RuntimeError("Published teacher records point to different snapshot paths")
            if cached and not Path(cached).is_absolute():
                raise RuntimeError("The registered teacher snapshot requires an absolute cache path")
            stored_pin = pin
            if not complete_pin(pin) and complete_pin(snapshot_record):
                pin = {k: snapshot_record[k] for k in ("model_id","revision","resolved_at","files")}
            refresh_pin = not complete_pin(pin)
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
            revoke()
            raise

        # A remote failure supplies no evidence about the local snapshot. Preserve its receipts.
        if refresh_pin:
            pin = hub_pin(hub, model_id, next(iter(revisions), None))
        if pin != stored_pin:
            write_json(pin_path, pin)
        snapshot = cached
        if snapshot is None:
            snapshot = download(model_id, revision=pin["revision"], token=False,
                                allow_patterns=["*.safetensors", "*.json", "*.model", "*.tiktoken",
                                                "*.jinja", "merges.txt", "README.md", "LICENSE*"], max_workers=4)
        try:
            manifests = verify_snapshot(snapshot, pin)
        except (FileNotFoundError, KeyError, TypeError, ValueError, RuntimeError):
            revoke()
            raise

        checked_snapshot = {"path": snapshot, **pin, "verified_sha256": manifests}
        checked_acquisition = {"status": "passed", "revision": pin["revision"],
                               "snapshot": snapshot, "verified_files": len(manifests)}
        if snapshot_record != checked_snapshot:
            write_json(snapshot_path, checked_snapshot)
        if acquisition != checked_acquisition:
            write_json(acquisition_path, checked_acquisition)
    return pin, snapshot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    evidence = root / "qualification" / os.environ["SLURM_JOB_ID"]
    evidence.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    from huggingface_hub import HfApi, snapshot_download
    pin, snapshot = acquire(root, "Qwen/Qwen3-8B", HfApi(token=False), snapshot_download)
    print("TEACHER_PIN", pin["revision"], flush=True)
    if args.download_only:
        print("TEACHER_ACQUISITION_PASSED", pin["revision"], flush=True)
        return
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Allocated device must support CUDA and BF16")
    props = torch.cuda.get_device_properties(0)
    if "H100" not in props.name:
        raise RuntimeError("The allocation does not contain the requested H100")
    record = {"job_id": os.environ["SLURM_JOB_ID"], "node": os.environ.get("SLURMD_NODENAME"),
              "gpu": props.name, "memory_bytes": props.total_memory,
              "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "torch": torch.__version__, "transformers": transformers.__version__,
              "cuda_runtime": torch.version.cuda, "teacher_revision": pin["revision"],
              "scope": "teacher access, deterministic greedy probes, and synthetic 8192-token feature qualification"}
    write_json(evidence / "environment.json", record)
    if props.total_memory < 75 * 1024 ** 3:
        raise RuntimeError("Qualification requires an H100 with at least 80 GB nominal memory")
    torch.manual_seed(42)
    a = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
    assert torch.isfinite(a @ a).all().item()
    del a
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    model.requires_grad_(False)
    probes = []
    with torch.inference_mode():
        for prompt in ["Write the integers from one through five.", "What is 19 plus 23? Answer briefly."]:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
            inputs = tokenizer(text, return_tensors="pt").to("cuda")
            outputs = [model.generate(**inputs, max_new_tokens=64, do_sample=False,
                                      pad_token_id=tokenizer.eos_token_id)[0].tolist() for _ in range(2)]
            if outputs[0] != outputs[1]:
                raise RuntimeError("Repeated greedy qualification outputs differ")
            probes.append({"prompt": prompt, "input_ids": inputs.input_ids[0].tolist(), "output_ids": outputs[0]})
        torch.cuda.reset_peak_memory_stats()
        token = tokenizer.encode(" the", add_special_tokens=False)[0]
        input_ids = torch.full((1, 8192), token, dtype=torch.long, device="cuda")
        start = time.monotonic()
        output = model(input_ids=input_ids, output_hidden_states=True, use_cache=True, logits_to_keep=1)
        torch.cuda.synchronize()
        record["feature_forward_seconds"] = time.monotonic() - start
        record["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        record["hidden_shapes"] = [list(h.shape) for h in output.hidden_states]
        record["native_kv_shapes"] = {str(i): [list(t.shape) for t in output.past_key_values[i]]
                                      for i in [1, 9, 17, 25, 33]}
        assert torch.isfinite(output.logits).all().item()
    record["greedy_probes"] = probes
    record["status"] = "passed"
    write_json(evidence / "teacher-check.json", record)
    print("TEACHER_QUALIFICATION_PASSED", json.dumps({k: record[k] for k in ["gpu", "memory_bytes", "peak_allocated_bytes", "feature_forward_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
