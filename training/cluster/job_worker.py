"""Claim reviewed Python work and resume interrupted attempts under a shared filesystem lease."""
import argparse
import ast
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import tempfile
import time
import uuid


def publish(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            json.dump(value, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(path)


def local_module(parts, roots):
    if not parts or not all(part.isidentifier() for part in parts):
        return None
    for root in roots:
        base = root.joinpath(*parts)
        for option in (base / "__init__.py", base.with_suffix(".py")):
            if option.is_file():
                return option.resolve()
    return None


def entrypoint(argv, cwd):
    if not isinstance(argv, list) or not argv or not all(isinstance(a, str) and a for a in argv):
        raise ValueError("Expected a nonempty argument vector")
    executable = Path(argv[0])
    if executable.suffix == ".py":
        source = (cwd / executable).resolve(strict=True)
        return source, [source.parent, cwd]
    if not re.fullmatch(r"python(?:\d+(?:\.\d+)?)?", executable.name):
        raise ValueError("Use a Python script or Python -m module as the reviewed entrypoint")
    args = list(argv[1:])
    while args and args[0] in {"-u", "-B"}:
        args.pop(0)
    if len(args) >= 2 and args[0] == "-m":
        parts = args[1].split(".")
        source = local_module(parts, [cwd])
        if source is None or source.name == "__init__.py":
            raise ValueError(f"Expected a Python module file under {cwd}: {args[1]}")
        return source, [cwd]
    if not args or args[0].startswith("-") or Path(args[0]).suffix != ".py":
        raise ValueError("Use an explicit .py entrypoint or a local -m module")
    source = (cwd / args[0]).resolve(strict=True)
    return source, [source.parent, cwd]


def local_dependencies(source, roots):
    tree = ast.parse(source.read_bytes(), filename=str(source))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name.split(".") for a in node.names]
            search = roots
        elif isinstance(node, ast.ImportFrom):
            search = [source.parents[node.level - 1]] if node.level else roots
            base = node.module.split(".") if node.module else []
            names = [base, *(base + [alias.name] for alias in node.names)]
        else:
            continue
        for parts in names:
            dep = local_module(parts, search)
            if dep is not None:
                yield dep
                for root in search:
                    if dep.is_relative_to(root):
                        for folder in dep.relative_to(root).parents:
                            init = root / folder / "__init__.py"
                            if folder != Path(".") and init.is_file():
                                yield init.resolve()
                        break


def verify(request):
    if request.get("reviewer") != "gpt-6.2-astra" or request.get("review_status") != "passed":
        raise ValueError("Work unit lacks the required Astra review")
    cwd = Path(request["cwd"]).resolve(strict=True)
    hashes = {(cwd / name).resolve(strict=True): value for name, value in request["source_hashes"].items()}
    if not hashes:
        raise ValueError("Work unit lacks reviewed source hashes")
    roots = [cwd]
    entries = [request["argv"]]
    if "resume_argv" in request:
        entries.append(request["resume_argv"])
    for command in entries + request.get("child_argvs", []):
        source, search = entrypoint(command, cwd)
        if source not in hashes:
            raise ValueError(f"Unhashed entrypoint: {source}")
        roots.extend(search)
        for folder in source.parents:
            if folder == cwd or not folder.is_relative_to(cwd):
                break
            init = folder / "__init__.py"
            if init.is_file() and init.resolve() not in hashes:
                raise ValueError(f"Unhashed package initializer: {init}")
    roots = list(dict.fromkeys(roots))
    for source, expected in hashes.items():
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Reviewed source has changed: {source}")
        if source.suffix == ".py":
            for dep in local_dependencies(source, roots):
                if dep not in hashes:
                    raise ValueError(f"Unhashed local import: {dep} from {source}")
    return cwd


def work(queue, stem, lock, stop, active_child):
    ready = queue / (stem + ".ready.json")
    active = queue / (stem + ".active.json")
    done = queue / (stem + ".finished.json")
    result = queue / (stem + ".result.json")
    attempts = queue / (stem + ".attempts")
    # The prior worker or its surviving child owns this same OS lock until both exit.
    if active.exists() and ready.exists():
        raise ValueError("Unit has both active and ready descriptors: " + stem)
    if done.exists() and not active.exists():
        if ready.exists():
            raise ValueError("Use a new unit ID for a completed or failed request: " + stem)
        return None
    if not active.exists() and not ready.exists():
        return None
    attempts.mkdir(exist_ok=True)
    logs = sorted(attempts.glob("*.json"))
    last = json.loads(logs[-1].read_text()) if logs else None
    interrupted = active.exists()
    if interrupted and last is None:
        # Legacy workers did not retain leases or launch records. Mark them for
        # operator reconciliation while independent, reviewable units proceed.
        marker = queue / (stem + ".legacy-owner-unknown.json")
        if not marker.exists():
            publish(marker, {"id": stem, "state": "unknown", "reason": "Legacy descriptor has no owner lease"})
        return None
    request = json.loads((active if interrupted else ready).read_text())
    request_sha = hashlib.sha256(json.dumps(request, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if last and last["request_sha256"] != request_sha:
        raise ValueError("Attempt identity differs from the reviewed work unit: " + stem)
    if interrupted and last["state"] in {"complete", "failed"}:
        publish(result, {**last, "request": request})
        active.replace(done)
        return last["exit_code"]
    if interrupted and last["state"] in {"claimed", "running"}:
        last.update(state="interrupted", reason="owner lease released without an exit receipt", finished=time.time())
        publish(logs[-1], last)
    sequence = 1 if last is None else last["attempt"] + 1
    record_file = attempts / f"{sequence:06d}.json"
    owner = {"host": socket.gethostname(), "pid": os.getpid(), "job_id": os.getenv("SLURM_JOB_ID"),
             "instance": uuid.uuid4().hex}
    record = {"id": request["id"], "job_id": owner["job_id"], "owner": owner, "attempt": sequence,
              "request_sha256": request_sha, "state": "claimed", "started": time.time()}
    publish(record_file, record)
    if not interrupted:
        ready.replace(active)
    status = 1
    try:
        cwd = verify(request)
        if interrupted:
            if not request.get("resume_argv"):
                raise ValueError("Interruption requires an explicitly reviewed resume_argv")
            command = request["resume_argv"]
            marker = request.get("resume_if_exists")
            if marker and not (cwd / marker).exists():
                command = request["argv"]
        else:
            command = request["argv"]
        log = record_file.with_suffix(".log")
        record.update(state="running", argv=command, log=str(log))
        publish(record_file, record)
        with log.open("ab", buffering=0) as handle:
            print("START_WORK", request["id"], sequence, flush=True)
            env = dict(os.environ, HPML_WORK_LEASE_FD=str(lock.fileno()))
            child = subprocess.Popen(command, cwd=cwd, stdout=handle, stderr=subprocess.STDOUT,
                                     env=env, start_new_session=True, pass_fds=(lock.fileno(),))
            active_child[0] = child
            if stop[0] is not None and child.poll() is None:
                try:
                    os.killpg(child.pid, stop[0])
                except ProcessLookupError:
                    pass
            status = child.wait()
            active_child[0] = None
    except (OSError, ValueError, KeyError, TypeError, SyntaxError) as exc:
        record["error"] = str(exc)
        print("WORK_ERROR", request["id"], exc, flush=True)
    state = "complete" if status == 0 else "failed"
    if request.get("resume_argv") and (status == 75 or (status < 0 and stop[0] is not None)):
        state = "interrupted"
    record.update(state=state, exit_code=status, finished=time.time())
    publish(record_file, record)
    publish(result, {**record, "request": request})
    if state != "interrupted":
        active.replace(done)
    print("END_WORK", request["id"], status, state, flush=True)
    return 75 if state == "interrupted" else status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--idle-seconds", type=int, default=1800)
    args = parser.parse_args()
    queue = args.root.resolve() / "queue"
    queue.mkdir(exist_ok=True)
    stop, child = [None], [None]
    def terminate(signum, frame):
        stop[0] = signum
        if child[0] is not None and child[0].poll() is None:
            try:
                os.killpg(child[0].pid, signum)
            except ProcessLookupError:
                pass
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGUSR1, terminate)
    idle_start = time.monotonic()
    while stop[0] is None and not (args.root / "STOP").exists():
        names = sorted({p.name.rsplit(".", 2)[0] for suffix in ("active", "ready")
                        for p in queue.glob("*." + suffix + ".json")})
        progressed = False
        for stem in names:
            if stop[0] is not None:
                break
            with (queue / (stem + ".lock")).open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                status = work(queue, stem, lock, stop, child)
            if status is None:
                continue
            if status:
                return status
            progressed = True
            idle_start = time.monotonic()
        if not progressed:
            if time.monotonic() - idle_start >= args.idle_seconds:
                return 0
            time.sleep(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
