"""Pin two additional Qwen3-8B comparisons without changing the original catalog."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..acquire_released import acquire_source, checked_source, verify_file, write_record

CATALOG = Path(__file__).with_name("peers.json")


def catalog():
    return json.loads(CATALOG.read_text())


def verify(key, path):
    entry = catalog()["models"][key]
    if path.name != entry["revision"] or set(entry["files"]) != {"config.json", "model.safetensors"}:
        raise ValueError("Unexpected release")
    hashes = {name: verify_file(path/name, info) for name, info in entry["files"].items()}
    c = json.loads((path/"config.json").read_text())
    d = c["dflash_config"]
    if (c["architectures"] != [entry["architecture"]] or c["block_size"] != 16
            or c["hidden_size"] != 4096 or c["vocab_size"] != 151936 or c["num_hidden_layers"] != 5
            or d["target_layer_ids"] != [1, 9, 17, 25, 33] or d["mask_token_id"] != 151669):
        raise ValueError("Unexpected backbone")
    return dict(key=key, id=entry["id"], revision=entry["revision"], sha256=hashes, path=str(path))


def resolve_peer(root, key):
    workspace = root/"research-reuse-dec12"/"peers"
    source = workspace/key
    checked_source(source, catalog()["sources"][key])
    receipt = json.loads((workspace/(key+".json")).read_text())
    path = Path(receipt["path"])
    if verify(key, path) != receipt:
        raise ValueError("Changed peer receipt")
    return path, source, receipt["revision"]


def main():
    from huggingface_hub import snapshot_download
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--models", nargs="+", choices=list(catalog()["models"]), default=list(catalog()["models"]))
    args = p.parse_args()
    workspace = args.root/"research-reuse-dec12"/"peers"
    workspace.mkdir(parents=True, exist_ok=True)
    for key in args.models:
        if args.fetch:
            entry = catalog()["models"][key]
            acquire_source(workspace/key, catalog()["sources"][key], download=True)
            snapshot = Path(snapshot_download(entry["id"], revision=entry["revision"], token=False,
                                             allow_patterns=list(entry["files"]), max_workers=2))
            checks = verify(key, snapshot)
            write_record(workspace/(key+".json"), checks)
            print("Verified", key, checks["sha256"], flush=True)
        else:
            print(key, resolve_peer(args.root, key)[-1], flush=True)


if __name__ == "__main__":
    main()
