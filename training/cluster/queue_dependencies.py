"""Check reviewed predecessors, file identities and transient storage admission without claiming work."""
from functools import lru_cache
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time


MAX_ALLOCATION = 12 * 3600
BOOTSTRAP_MARGIN = 600


def request_digest(request):
    return hashlib.sha256(json.dumps(request, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value)


def valid_id(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value)


def file_stamp(path):
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


@lru_cache(maxsize=4096)
def read_json(path, stamp):
    data = json.loads(path.read_bytes())
    if file_stamp(path) != stamp:
        raise ValueError(f"Receipt changed during read: {path}")
    return data


def read(path):
    return read_json(path, file_stamp(path))


@lru_cache(maxsize=8192)
def file_sha(path, stamp):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 << 20), b""):
            h.update(chunk)
    if file_stamp(path) != stamp:
        raise ValueError(f"Receipt changed during hashing: {path}")
    return h.hexdigest()


def file_evidence(root, items, *, must_exist=False, capture=False):
    if not isinstance(items, list):
        raise ValueError("Receipt specifications must form a list")
    evidence = {}
    for item in items:
        if not isinstance(item, dict) or set(item) - {"path", "fields", "sha256"}:
            raise ValueError("Unknown receipt specification")
        name = item.get("path")
        if not isinstance(name, str) or not name or name in evidence:
            raise ValueError("Receipt paths must be nonempty and unique")
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Receipt is outside training root: {name}")
        expected = item.get("sha256")
        fields = item.get("fields", {})
        if ("sha256" in item and not valid_sha(expected)) or not isinstance(fields, dict):
            raise ValueError(f"Invalid receipt digest or predicates for {name}")
        if not path.exists():
            if must_exist:
                raise ValueError(f"Missing registered output receipt: {name}")
            return None
        if not path.is_file():
            raise ValueError(f"Receipt path is not a file: {name}")
        stamp = file_stamp(path)
        sha = file_sha(path, stamp) if expected or capture else None
        if expected and sha != expected:
            raise ValueError(f"Receipt checksum mismatch: {name}")
        if fields:
            doc = read_json(path, stamp)
            for field, wanted in fields.items():
                current = doc
                for segment in field.split("."):
                    if not isinstance(current, dict) or segment not in current:
                        raise ValueError(f"Missing {field} in receipt {name}")
                    current = current[segment]
                if type(current) is not type(wanted) or current != wanted:
                    raise ValueError(f"Unexpected {field} in receipt {name}")
        evidence[name] = sha
    return evidence


def prerequisites(queue, request):
    root = queue.parent
    edges = request.get("requires_units", [])
    if not isinstance(edges, list):
        raise ValueError("requires_units must be a list")
    seen = set()
    waiting = False
    for edge in edges:
        if not isinstance(edge, dict) or set(edge) != {"id", "request_sha256"}:
            raise ValueError("Each predecessor needs an id and request_sha256")
        name, sha = edge["id"], edge["request_sha256"]
        if not valid_id(name) or name == request["id"] or name in seen or not valid_sha(sha):
            raise ValueError(f"Invalid or repeated predecessor: {name}")
        seen.add(name)
        finished = queue / (name + ".finished.json")
        if not finished.exists():
            # A new descriptor arrives by atomic rename; an interruption remains pending.
            for suffix in ("active", "ready"):
                try:
                    predecessor = read(queue / (name + "." + suffix + ".json"))
                except FileNotFoundError:
                    continue
                if predecessor.get("id") != name or request_digest(predecessor) != sha:
                    raise ValueError(f"Predecessor descriptor has another identity: {name}")
                break
            waiting = True
            continue
        predecessor = read(finished)
        result = read(queue / (name + ".result.json"))
        if (predecessor.get("id") != name or predecessor.get("reviewer") != "gpt-6.2-astra"
                or predecessor.get("review_status") != "passed" or request_digest(predecessor) != sha
                or result.get("id") != name or result.get("request_sha256") != sha
                or result.get("request") != predecessor):
            raise ValueError(f"Predecessor receipt has another identity: {name}")
        if result.get("state") != "complete" or type(result.get("exit_code")) is not int or result["exit_code"] != 0:
            raise ValueError(f"Predecessor ended with {result.get('state')}: {name}")
        evidence = file_evidence(root, predecessor.get("produces", []), must_exist=True, capture=True)
        if result.get("outputs", {}) != evidence:
            raise ValueError(f"Recorded predecessor output bytes changed: {name}")
    if waiting:
        return False
    legacy = request.get("prerequisites", [])
    if not isinstance(legacy, list) or not all(isinstance(path, str) for path in legacy):
        raise ValueError("Legacy prerequisites must list file paths")
    pinned = request.get("prerequisite_receipts", {})
    if not isinstance(pinned, dict) or not all(isinstance(k,str) and valid_sha(v) for k,v in pinned.items()):
        raise ValueError("Legacy prerequisite receipts must map paths to SHA-256 values")
    static = [{"path": name} for name in legacy if name not in pinned]
    static += [{"path": name, "sha256": sha} for name, sha in pinned.items()]
    if file_evidence(root, static) is None:
        return False
    return file_evidence(root, request.get("requires_files", [])) is not None


def required_seconds(root, request):
    """Estimate one complete optimizer boundary, preserving an explicit fixed minimum."""
    needed=request.get("min_remaining_seconds",0)
    estimates=request.get("walltime_estimates",[])
    if type(needed) is not int or needed<0 or not isinstance(estimates,list):
        raise ValueError("Invalid allocation time constraint")
    for spec in estimates:
        if not isinstance(spec,dict) or set(spec)!={"path","field","multiplier","padding_seconds"}:
            raise ValueError("Invalid qualified wall-time estimator")
        multiplier,padding=spec["multiplier"],spec["padding_seconds"]
        if type(multiplier) not in (int,float) or not math.isfinite(multiplier) or multiplier<=0 or type(padding) is not int or padding<0:
            raise ValueError("Invalid qualified time multiplier or margin")
        path=(root/spec["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Timing evidence must be inside the training root")
        if not path.is_file():
            return None
        node=read(path)
        if node.get("status")!="passed":
            raise ValueError(f"Unverified timing receipt: {path}")
        for part in spec["field"].split("."):
            node=node[int(part)] if isinstance(node,list) and part.isdigit() else node[part]
        if type(node) not in (int,float) or not math.isfinite(node) or node<=0:
            raise ValueError(f"Invalid measured time: {spec['field']}")
        needed=max(needed, math.ceil(node*multiplier)+padding)
    if needed+BOOTSTRAP_MARGIN>MAX_ALLOCATION:
        raise ValueError(f"Estimated optimizer boundary needs {needed}s plus {BOOTSTRAP_MARGIN}s for startup, beyond the registered 12-hour allocation")
    return needed


@lru_cache(maxsize=8)
def scheduler_deadline(job, bucket):
    try:
        raw=subprocess.run(["squeue","-h","-j",job,"-o","%L"],text=True,capture_output=True,
                           check=True,timeout=8).stdout.strip()
        parts=raw.split("-")
        day=int(parts[0]) if len(parts)==2 else 0
        clock=[int(s) for s in parts[-1].split(":")]
        if len(clock)==2:
            clock.insert(0,0)
        if len(clock)!=3 or min(clock)<0:
            return 0
        return time.time()+day*86400+clock[0]*3600+clock[1]*60+clock[2]
    except (OSError,ValueError,subprocess.SubprocessError):
        return 0


def remaining_seconds():
    end=os.getenv("SLURM_JOB_END_TIME","")
    if end.isdigit() and int(end)>0:
        return int(end)-time.time()
    return scheduler_deadline(os.getenv("SLURM_JOB_ID",""),int(time.monotonic()//30))-time.time()


def reserve_storage(queue, stem, amount, *, inspect_only=False):
    """Admit against shared free bytes and bookings protected by the inherited task lock."""
    if type(amount) is not int or amount < 0:
        raise ValueError("min_free_bytes must be a nonnegative integer")
    if not amount:
        return True
    bookings = queue / ".storage"
    bookings.mkdir(exist_ok=True)
    with (bookings / "admission.lock").open("a") as admission:
        fcntl.flock(admission, fcntl.LOCK_EX)
        reserved = 0
        for marker in bookings.glob("*.json"):
            name = marker.stem
            if name == stem:
                continue
            with (queue / (name + ".lock")).open("a") as other:
                try:
                    fcntl.flock(other, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    reserved += int(marker.read_text())
                else:
                    marker.unlink(missing_ok=True)
        stat = os.statvfs(queue.parent)
        if stat.f_bavail * stat.f_frsize < reserved + amount:
            return False
        if inspect_only:
            return True
        marker = bookings / (stem + ".json")
        # Serialize writes and reads under admission.lock, and publish the complete booking atomically.
        temp = marker.with_suffix(".tmp")
        temp.write_text(str(amount))
        temp.replace(marker)
        return marker
