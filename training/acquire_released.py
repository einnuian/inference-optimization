"""Inventory, acquire or verify immutable public Qwen3-8B drafter releases."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import tempfile


CATALOG = Path(__file__).with_name("released_qwen3_8b.json")


def load_catalog():
    return json.loads(CATALOG.read_text())


def write_record(path, record):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as dst:
        tmp = Path(dst.name)
        try:
            json.dump(record, dst, indent=2)
            dst.write("\n")
            dst.flush()
            os.fsync(dst.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def checked_source(root, source):
    git = ["git", "-C", str(root)]
    head = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.run(git + ["diff", "--quiet", "HEAD"]).returncode
    extra = subprocess.check_output(git + ["ls-files", "--others", "--exclude-standard", "-z"])
    def build_artifact(item):
        parts = Path(os.fsdecode(item)).parts
        return (parts[0] in {"build", "dist"} or "__pycache__" in parts
                or any(part.endswith(".egg-info") for part in parts[:-1]))
    unknown = [path for path in extra.split(b"\0") if path and not build_artifact(path)]
    if head != source["revision"] or dirty or unknown:
        raise ValueError(f"Source checkout differs from the registered revision: {root}")


def acquire_source(root, source, download):
    if not root.exists() and download:
        with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
            checkout = Path(tmp) / "checkout"
            url = "https://github.com/" + source["github"] + ".git"
            subprocess.run(["git", "init", "--quiet", str(checkout)], check=True)
            git = ["git", "-C", str(checkout)]
            subprocess.run(git + ["fetch", "--quiet", "--depth=1", url, source["revision"]], check=True)
            subprocess.run(git + ["checkout", "--quiet", "--detach", "FETCH_HEAD"], check=True)
            checked_source(checkout, source)
            checkout.rename(root)
    checked_source(root, source)


def verify_file(path, spec):
    if not any(k in spec for k in ("sha256", "git_blob_sha1")):
        raise ValueError(f"Missing checksum for {path.name}")
    for name, length in (("sha256", 64), ("git_blob_sha1", 40)):
        if name in spec and not re.fullmatch(f"[a-f0-9]{{{length}}}", spec[name]):
            raise ValueError(f"Invalid {name} for {path.name}")
    if not path.is_file() or path.stat().st_size != spec["size"]:
        raise ValueError(f"Missing or wrong-sized release file: {path.name}")
    sha = hashlib.sha256()
    blob = hashlib.sha1(f"blob {spec['size']}\0".encode())
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            sha.update(chunk)
            if "git_blob_sha1" in spec:
                blob.update(chunk)
    if ("sha256" in spec and sha.hexdigest() != spec["sha256"]) or (
            "git_blob_sha1" in spec and blob.hexdigest() != spec["git_blob_sha1"]):
        raise ValueError(f"Pinned release checksum differs: {path.name}")
    return sha.hexdigest()


def validate_config(key, cfg):
    if key == "peagle":
        body = cfg["transformer_layer_config"]
        target_id = cfg["speculators_config"]["verifier"]["name_or_path"].lower()
        widths = [p["speculative_tokens"] for p in cfg["speculators_config"]["proposal_methods"]]
        matches = (cfg["eagle_aux_hidden_state_layer_ids"] == [2,18,33] and cfg["num_depths"] == 7
                   and 7 in widths and target_id == "qwen/qwen3-8b" and body["num_hidden_layers"] == 4)
    else:
        body = cfg
        taps = cfg.get("target_layer_ids", cfg.get("dflash_config", {}).get("target_layer_ids"))
        if key == "dflash-author":
            matches = cfg["block_size"] == 16 and cfg["num_hidden_layers"] == 5
        elif key == "eagle3":
            matches = cfg["ttt_length"] == 7 and cfg["num_hidden_layers"] == 1
        else:
            matches = (cfg["block_size"] == 7 and cfg["num_hidden_layers"] == 5 and
                       cfg["markov_rank"] == (256 if key == "dspark" else 0) and
                       cfg["enable_confidence_head"] is (key == "dspark"))
        matches = matches and taps == [1,9,17,25,33]
        if key == "eagle3":
            matches = matches and cfg["target_model_name_or_path"] == "Qwen/Qwen3-8B"
    if not matches or body["hidden_size"] != 4096 or body["vocab_size"] != 151936:
        raise ValueError(f"Checkpoint config is incompatible with the registered {key} geometry")


def verify_release(key, snapshot, release):
    if snapshot.name != release["revision"]:
        raise ValueError("Snapshot name differs from registered commit")
    files = release["files"]
    if "config.json" not in files or any(Path(name).name != name for name in files):
        raise ValueError("Release requires a registered config and safe snapshot filenames")
    shards = {name for name in files if name.endswith(".safetensors")}
    index = "model.safetensors.index.json"
    if not shards or (index not in files and shards != {"model.safetensors"}):
        raise ValueError("Release requires monolithic weights or registered indexed shards")
    if any("sha256" not in files[name] for name in shards):
        raise ValueError("Weights require SHA-256 digests")
    checks = {name: verify_file(snapshot / name, spec) for name, spec in files.items()}
    if index in files:
        mapped = json.loads((snapshot / index).read_text()).get("weight_map")
        if not isinstance(mapped, dict) or not mapped or set(mapped.values()) != shards:
            raise ValueError("Model index and registered weight shards differ")
    cfg = json.loads((snapshot / "config.json").read_text())
    if cfg["architectures"] != [release["architecture"]]:
        raise ValueError("Release architecture differs from its registration")
    validate_config(key, cfg)
    return {"status":"verified", "key":key, "id":release["id"], "revision":release["revision"],
            "path":str(snapshot), "sha256":checks, "architecture":release["architecture"],
            "catalog_sha256":hashlib.sha256(CATALOG.read_bytes()).hexdigest()}


def main():
    catalog = load_catalog()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("inventory","acquire","verify-cache"))
    p.add_argument("--root", type=Path, help="Training root with sources/ and released-checkpoints/.")
    p.add_argument("--models", choices=list(catalog["models"]), nargs="+")
    p.add_argument("--sources", choices=list(catalog["sources"]), nargs="+")
    args = p.parse_args()
    if args.action == "inventory":
        print(json.dumps(catalog, indent=2))
        return
    if not args.root:
        p.error("Acquisition and verification require --root")
    selected = args.models or ([] if args.sources else list(catalog["models"]))
    folder = args.root.resolve() / "released-checkpoints"
    folder.mkdir(parents=True, exist_ok=True)
    sources = args.root.resolve() / "sources"
    sources.mkdir(exist_ok=True)
    from huggingface_hub import snapshot_download
    for key in args.sources or ():
        with (folder / (key + ".source.lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            acquire_source(sources / key, catalog["sources"][key], args.action == "acquire")
            print(f"Verified {key} source at {catalog['sources'][key]['revision']}", flush=True)
    for key in selected:
        model = catalog["models"][key]
        record = folder / (key + ".json")
        with (folder / (key + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                snapshot = Path(snapshot_download(model["id"], revision=model["revision"], token=False,
                                                  allow_patterns=list(model["files"]),
                                                  local_files_only=args.action == "verify-cache"))
                verified = verify_release(key, snapshot, model)
                write_record(record, verified)
                print(json.dumps(verified), flush=True)
            except Exception:
                record.unlink(missing_ok=True)
                raise


if __name__ == "__main__":
    main()
