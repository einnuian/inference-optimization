"""Copy the pinned Qwen files into a private directory on the assigned node."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

RECORD = "967d90e85013d7c6a4672c59fdc27336cd0ddc11d7003e8a92199c3a313ca96d"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
LINKS = ("envs", "data", "sources", "released-checkpoints", "research-reuse-dec12", "study-local-round1")


def copy_verified(source, dest, expected):
    checksum = hashlib.sha256()
    with source.open("rb") as src, dest.open("xb") as out:
        while chunk := src.read(4*1024*1024):
            out.write(chunk)
            checksum.update(chunk)
    if checksum.hexdigest() != expected:
        raise ValueError(f"Changed teacher asset {source.name}")
    dest.chmod(0o400)
    return dest.stat().st_size


def prepare(root, target):
    raw = (root/"teacher-snapshot.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != RECORD:
        raise ValueError("Unrecognized teacher receipt")
    obj = json.loads(raw)
    source = Path(obj["path"])
    files = obj["verified_sha256"]
    if (obj["model_id"] != "Qwen/Qwen3-8B" or obj["revision"] != REVISION or source.name != REVISION
            or not source.is_absolute() or not files or any(k != Path(k).name or k in ("", ".", "..") for k in files)):
        raise ValueError("Unexpected snapshot or file name")
    sizes = {k: (source/k).stat().st_size for k in files}
    if shutil.disk_usage(target.parent).free < sum(sizes.values()):
        raise OSError("Insufficient local scratch for the pinned teacher")
    target.mkdir(mode=0o700, exist_ok=False)
    model = target/REVISION
    model.mkdir(mode=0o700)
    def one(name):
        return copy_verified(source/name, model/name, files[name])
    with ThreadPoolExecutor(max_workers=2) as pool:
        total = sum(pool.map(one, sorted(files, key=sizes.get, reverse=True)))
    for k in LINKS:
        directory = (root/k).resolve(strict=True)
        if not directory.is_dir():
            raise ValueError("Missing training directory")
        (target/k).symlink_to(directory, target_is_directory=True)
    obj["path"] = str(model.resolve(strict=True))
    with (target/"teacher-snapshot.json").open("x") as out:
        json.dump(obj, out, sort_keys=True)
    return total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("target", type=Path)
    a = p.parse_args()
    tmp = Path(os.environ["TMPDIR"])
    if (not str(tmp).startswith("/local/slurm-job-") or tmp.is_symlink() or tmp.stat().st_uid != os.getuid()
            or not a.target.parent.resolve(strict=True).is_relative_to(tmp.resolve(strict=True))):
        raise ValueError("Use private local Slurm scratch")
    start = time.monotonic()
    total = prepare(a.root, a.target)
    print("Verified local teacher", total, "bytes in", time.monotonic()-start, "seconds", RECORD, flush=True)


if __name__ == "__main__":
    main()
