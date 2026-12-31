"""Check Insomnia storage before writing H100 training outputs."""

import os
from pathlib import Path
import pwd
import re
import shutil
import subprocess

_QUOTA = "/usr/lpp/mmfs/bin/mmlsquota"
_EDU = Path("/insomnia001/depts/edu/users")


def _target(folder):
    uid = os.geteuid()
    account = pwd.getpwuid(uid)
    user = account.pw_name
    if (uid != os.getuid() or account.pw_uid != uid or os.environ.get("USER") != user
            or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", user)):
        raise RuntimeError("The Insomnia user must match the process identity.")
    if not folder.is_absolute() or ".." in folder.parts:
        raise ValueError(f"Expected an absolute output path without traversal, got {folder}")
    home = Path(os.environ["HOME"])
    if not home.is_absolute() or home.resolve(strict=True) != Path(account.pw_dir).resolve(strict=True):
        raise RuntimeError("HOME must match the account home directory.")
    roots = {"home": home.resolve(strict=True) / "hpml-data", "edu": _EDU / user / "hpml-baselines"}
    if folder.is_relative_to(home):
        folder = roots["home"].parent / folder.relative_to(home)
    matches = [name for name, root in roots.items() if folder.is_relative_to(root)]
    if len(matches) != 1:
        raise ValueError(f"Unknown Insomnia output path {folder}")
    fileset = matches[0]
    root = roots[fileset]
    if root.resolve(strict=True) != root or not root.is_dir() or root.stat().st_uid != uid:
        raise RuntimeError(f"Untrusted storage root {root}")

    # lstat detects dangling links so a missing child cannot hide a redirected parent.
    parent = folder
    while True:
        try:
            parent.lstat()
            break
        except FileNotFoundError:
            if parent == root:
                raise
            parent = parent.parent
    resolved = parent.resolve(strict=True)
    target = resolved / folder.relative_to(parent)
    if (not resolved.is_relative_to(root)
            or not resolved.is_dir() or resolved.stat().st_dev != root.stat().st_dev
            or resolved.stat().st_uid != uid):
        raise RuntimeError(f"Untrusted output directory {parent} resolves to {resolved}")
    return user, fileset, resolved, target


def _allowance(values, scale, required):
    used, soft, hard, pending = map(int, values)
    ceilings = [value for value in (soft, hard) if value]
    if not ceilings and required:
        raise RuntimeError(f"Missing mandatory quota limit in {values}")
    return max(0, min(ceilings) - used - pending) * scale if ceilings else None


def _parse(text, flag, name, fileset):
    lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    user_query = flag == "-u"
    header = "Filesystem Fileset type" if user_query else "Filesystem type"
    header += " KB quota limit in_doubt grace | files quota limit in_doubt grace Remarks"
    if lines[:2] != ["Block Limits | File Limits", header]:
        raise RuntimeError(f"Expected an Insomnia KB quota report for {name}, got {lines[:2]}")
    rows = {}
    for line in lines[2:]:
        fields = line.split()
        key = fields[1] if user_query and len(fields) > 1 else fileset
        prefix = ["insomnia", key, "USR"] if user_query else ["insomnia", "FILESET"]
        row = fields[len(prefix):]
        if (fields[:len(prefix)] != prefix or len(row) != 12
                or row[4:6] != ["none", "|"] or row[10:] != ["none", "insomnia.ins"]
                or not re.fullmatch(r"[a-zA-Z0-9_.-]+", key)
                or not all(re.fullmatch(r"[0-9]+", field) for field in row[:4] + row[6:10])):
            raise RuntimeError(f"Unrecognized Insomnia quota output for {name}: {line}")
        if key in rows:
            raise RuntimeError(f"Duplicate quota rows for {name} on {key}")
        rows[key] = row
    if fileset not in rows:
        raise RuntimeError(f"Missing quota row for {name} on {fileset}")
    return rows[fileset]


def _query(flag, name, fileset):
    command = [_QUOTA, flag, name, "--block-size", "1K", "insomnia"]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30,
                                env={**os.environ, "LC_ALL": "C"}, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Quota query failed for {name}: {exc} {getattr(exc, 'stderr', '')}") from exc
    if result.returncode or result.stderr.strip():
        raise RuntimeError(f"Quota query for {name} returned diagnostics: {result.stderr}")
    row = _parse(result.stdout, flag, name, fileset)
    required = flag == "-j" or fileset == "home"
    return dict(available_bytes=_allowance(row[:4], 1024, required),
                available_files=_allowance(row[6:10], 1, required),
                block_size=1024, row=row)


def require_space(folder: Path, needed_bytes: int, needed_files: int) -> dict:
    """Return current headroom if both totals, including caller margins, fit."""
    if any(type(value) is not int or value < 0 for value in (needed_bytes, needed_files)):
        raise ValueError("Storage requirements must be nonnegative integers.")
    user, fileset, parent, target = _target(Path(folder))
    free = shutil.disk_usage(parent).free
    stats = os.statvfs(parent)
    if free < 0 or not 0 <= stats.f_favail <= stats.f_files or stats.f_files <= 0:
        raise RuntimeError(f"Invalid filesystem counters at {parent}")
    limits = {"filesystem": dict(available_bytes=free, available_files=stats.f_favail),
              "user": _query("-u", user, fileset)}
    if fileset == "edu":
        limits["fileset"] = _query("-j", fileset, fileset)
    available = {key: min(limit[key] for limit in limits.values() if limit[key] is not None)
                 for key in ("available_bytes", "available_files")}
    if available["available_bytes"] < needed_bytes or available["available_files"] < needed_files:
        raise RuntimeError(f"Insufficient storage at {target}. Need {needed_bytes} bytes and "
                           f"{needed_files} files. Available {available}. Limits {limits}")
    return dict(folder=str(target), fileset=fileset, needed_bytes=needed_bytes,
                needed_files=needed_files, limits=limits, **available)
