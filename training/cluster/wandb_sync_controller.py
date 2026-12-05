"""Keep the local-round1 W&B tracker running in independent CPU allocations."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time

from . import dispatch_queue as dispatch

SOURCE = Path(__file__).resolve().parents[2]
BATCH = Path(__file__).with_suffix(".sbatch")
INTERVAL = 300


class UnregisteredTracker(RuntimeError):
    """An allocation cannot own the tracking loop without a confirmed submission."""


def directory(root):
    return root / "tracking" / "wandb-auto-sync"


@contextmanager
def ledger(root):
    folder = directory(root)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = folder / "controller.json"
        state = json.loads(path.read_bytes()) if path.exists() else {
            "root": str(root), "source": str(SOURCE), "interval_seconds": INTERVAL,
            "scope": "local-round1 five trained methods and ten response measurements",
            "submissions": {}, "complete": False}
        if (state["root"] != str(root) or state["source"] != str(SOURCE)
                or state["interval_seconds"] != INTERVAL):
            raise ValueError("The tracker ledger belongs to another deployment")
        yield state, lambda: dispatch.job_worker.publish(path, state)


def stopped(root):
    return (root / "STOP").exists() or (directory(root) / "STOP").exists()


def completed(root):
    path = directory(root) / "sync-status.json"
    return path.exists() and json.loads(path.read_bytes()).get("all_complete") is True


def register(root, state, persist, ordinal, previous=None):
    args = [f"--output={directory(root)}/controller-%j.log"]
    args.append("--hold" if ordinal == 1 else f"--dependency=afterany:{previous}")
    args.extend([str(BATCH), str(SOURCE), str(root), str(ordinal)])
    return dispatch.submit_once(state, persist, f"tracker-{ordinal}",
                                f"hpml-wandb-{SOURCE.name[:10]}-{ordinal}", args)


def arm(root):
    with ledger(root) as (state, persist):
        if stopped(root) or state["complete"]:
            return
        first = register(root, state, persist, 1)
        if not first:
            raise RuntimeError("The initial tracker submission remains unconfirmed")
        successor = register(root, state, persist, 2, first)
        if not successor:
            raise RuntimeError("The tracker successor submission remains unconfirmed")
    row = dispatch.command("squeue", "--me", "-h", "-j", first, "-o", "%T|%r")
    if row == "PENDING|JobHeldUser":
        dispatch.command("scontrol", "release", first)
    print(json.dumps({"tracker_job": first, "successor_job": successor,
                      "interval_seconds": INTERVAL}), flush=True)


def ensure_successor(root, ordinal, job):
    with ledger(root) as (state, persist):
        record = state["submissions"].get(f"tracker-{ordinal}")
        if (not isinstance(job, str) or not job.isdigit() or record is None
                or record.get("job_id") != job):
            raise UnregisteredTracker("An unregistered job attempted to run the tracker")
        if stopped(root) or state["complete"] or completed(root):
            if completed(root):
                state.update(complete=True, completed_at=time.time())
                persist()
            return False
        if not register(root, state, persist, ordinal + 1, job):
            raise RuntimeError("The tracker successor remains unconfirmed")
        return True


def sync(root, stop):
    process = subprocess.Popen([sys.executable, "-m", "training.sync_wandb",
                                "--root", str(root), "--once"],
                               cwd=SOURCE, start_new_session=True)
    deadline = time.monotonic() + 1200
    while process.poll() is None:
        if stop.wait(1) or time.monotonic() >= deadline:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            return 75
    return process.returncode


def watch(root, ordinal):
    stop = threading.Event()
    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, lambda signum, frame: stop.set())
    job = os.environ.get("SLURM_JOB_ID")
    while not stop.is_set():
        try:
            if not ensure_successor(root, ordinal, job):
                return 0
            status = sync(root, stop)
            dispatch.job_worker.publish(directory(root) / "controller-health.json", {
                "job_id": job, "checked_at": time.time(), "sync_exit_code": status,
                "interval_seconds": INTERVAL})
            if status == 0 and completed(root):
                with ledger(root) as (state, persist):
                    state.update(complete=True, completed_at=time.time())
                    persist()
                return 0
        except UnregisteredTracker:
            raise
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            print("TRACKER_RETRY", str(exc), flush=True)
        stop.wait(INTERVAL)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("arm", "watch"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--ordinal", type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    if SOURCE.parent != root / "source-releases" or not re.fullmatch("[0-9a-f]{40}", SOURCE.name):
        parser.error("Run the tracker from its immutable source release")
    if args.action == "arm":
        arm(root)
        return 0
    if args.ordinal is None or args.ordinal < 1:
        parser.error("Supply the registered positive tracker ordinal")
    return watch(root, args.ordinal)


if __name__ == "__main__":
    sys.exit(main())
