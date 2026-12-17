"""Keep selected candidates and record validated metadata before retiring superseded weights."""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path, record):
    data = json.dumps(record, indent=2, sort_keys=True) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        staged = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(staged, path)
            sync_dir(path.parent)
        finally:
            staged.unlink(missing_ok=True)


def sha_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


class CandidateRetention:
    """The caller holds the exclusive training-directory lock throughout."""
    def __init__(self, run, enabled):
        self.run, self.enabled = run, enabled
        self.records = run / "candidate-records"
        if enabled:
            self.records.mkdir(exist_ok=True)
            sync_dir(run)

    def record_path(self, candidate):
        if not re.fullmatch(r"(epoch-[0-9]+|candidate-step-[0-9]+)\.pt", candidate):
            raise ValueError("Unexpected candidate weight filename")
        return self.records / (candidate + ".json")

    def reserve(self, candidate):
        if not self.enabled:
            return
        record = self.record_path(candidate)
        if record.exists():
            return
        if (self.run / candidate).exists():
            raise FileExistsError(f"Preserving existing unmanaged candidate {candidate}")
        write_json(record, {"candidate": candidate, "state": "reserved"})

    def validated(self, candidate, metadata):
        if not self.enabled:
            return
        record = self.record_path(candidate)
        if not record.is_file():
            raise RuntimeError("Candidate was never registered")
        weight = self.run / candidate
        digest = sha_file(weight)
        write_json(record, {"candidate": candidate, "state": "validated", "sha256": digest,
                            "size_bytes": weight.stat().st_size, "validation": metadata})

    def prune(self, selected_manifest, eligible_through):
        if not self.enabled or not selected_manifest.exists():
            return
        selected = json.loads(selected_manifest.read_text())["candidate"]
        self.record_path(selected)
        if int(selected[:-3].rsplit("-", 1)[1]) > eligible_through:
            # A crash can leave selection one validation ahead of the durable optimizer.
            return
        winner = self.run / selected
        winner_record = self.record_path(selected)
        if not winner.is_file() or not winner_record.is_file():
            raise RuntimeError("The selected candidate lacks durable weights or metadata")
        winner_metadata = json.loads(winner_record.read_text())
        if winner_metadata["state"] != "validated" or winner_metadata["size_bytes"] != winner.stat().st_size:
            raise RuntimeError("The selected candidate has incomplete weights or metadata")
        verified_winner = False
        for path in self.records.glob("*.pt.json"):
            record = json.loads(path.read_text())
            name = record["candidate"]
            ordinal = int(name[:-3].rsplit("-", 1)[1])
            if self.record_path(name) != path or name == selected or ordinal > eligible_through:
                continue
            if record["state"] not in {"validated", "retiring"}:
                continue
            if not verified_winner:
                if winner.is_symlink() or sha_file(winner) != winner_metadata["sha256"]:
                    raise RuntimeError("Preserving fallback candidates because selected weights failed verification")
                verified_winner = True
            weight = self.run / name
            if weight.is_symlink():
                raise RuntimeError(f"Preserving replaced candidate {name}")
            if weight.exists():
                if weight.stat().st_size != record["size_bytes"] or sha_file(weight) != record["sha256"]:
                    raise RuntimeError(f"Preserving modified candidate {name}")
                record["state"] = "retiring"
                write_json(path, record)
                weight.unlink()
                sync_dir(self.run)
            elif record["state"] != "retiring":
                raise RuntimeError(f"Candidate disappeared before retirement: {name}")
            record["state"] = "retired"
            write_json(path, record)
