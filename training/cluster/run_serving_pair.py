"""Qualify one optimized serving method on one physical H100 and retry interrupted pairs together."""
import argparse
import fcntl
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import signal
import sys
from uuid import UUID

from .run_released_queue import digest, pinned_environment, run_child, terminate
from ..acquire_released import load_catalog, write_record
from ..qualify_development_serving import CAP, ROUTES
from ..qualify_released import PROMPTS, peagle_build
from ..released_development import gate


def stages(method, root, gates, output, python):
    command = [str(python), "-m", "training.qualify_development_serving"]
    options = ["--method", method, "--root", str(root), "--gates", str(gates), "--output", str(output)]
    return [command + [stage] + options for stage in ("ar", "draft", "compare")]


def verified_pair(folder, identity):
    paths = [folder / (stage + ".json") for stage in ("ar", "draft")]
    passed_path = folder / "serving-v2.passed.json"
    passed = json.loads(passed_path.read_text())
    ar, draft = [json.loads(path.read_text()) for path in paths]
    served = ar["identity"]
    if (passed["status"] != "passed" or passed["identity"] != served or draft["identity"] != served
            or passed["stage_sha256"] != [digest(path) for path in paths]
            or ar["stage"] != "ar" or draft["stage"] != "draft"
            or any(served[k] != identity[k] for k in ("method", "target_revision", "draft_revision"))
            or served["runner"] != "V2" or served["speculative_method"] != ROUTES[identity["method"]]
            or served["cap"] != CAP or UUID(served["gpu_uuid"]).int == 0
            or served["packages"] != identity["packages"] or served["patched_build"] != identity["patched_build"]
            or served["code_sha256"] != identity["inference_sha256"]):
        raise ValueError("The optimized serving receipt differs from the registered target, runtime or stages")
    if (ar["rows"] != draft["rows"] or len(draft["rows"]) != len(PROMPTS)
            or any(not row["prompt_ids"] or not 0 < len(row["completion_ids"]) <= CAP for row in draft["rows"])
            or len(draft["traces"]) != len(PROMPTS)
            or not any(r["submitted"] == 7 for trace in draft["traces"] for r in trace["rounds"])):
        raise ValueError("The optimized runner must preserve greedy tokens and submit a full seven-token proposal")
    return {"gpu_uuid": served["gpu_uuid"], "comparison_sha256": digest(passed_path)}


def run_pair(folder, identity, commands, execute, stop):
    complete = folder / "completed-pair.json"
    if complete.exists():
        previous = json.loads(complete.read_text())
        if previous != {"identity": identity, **verified_pair(folder, identity)}:
            raise ValueError("Previously completed optimized serving evidence changed")
        return 0
    # Two short prompts make full replay practical. A single process owns both fresh stages.
    for argv in commands:
        if stop["signal"]:
            return 75
        code = execute(argv)
        if code:
            return code
    write_record(complete, {"identity": identity, **verified_pair(folder, identity)})
    return 75 if stop["signal"] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=tuple(ROUTES))
    for option in ("root", "gates", "output"):
        parser.add_argument("--" + option, required=True, type=Path)
    args = parser.parse_args()
    root, gates, output = (p.resolve() for p in (args.root, args.gates, args.output))
    source = Path.cwd().resolve()
    if source.parent != root / "source-releases" or not re.fullmatch(r"[0-9a-f]{40}", source.name):
        raise ValueError("The worker requires the reviewed full-commit source directory")
    env = pinned_environment(source)
    state = {"signal": None, "child": None}
    def stop(signum, frame):
        state["signal"] = signum
        terminate(state["child"])
    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, stop)
    method = args.method
    folder = output / method
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".serving-pair.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lease = [lock.fileno()]
        if "HPML_WORK_LEASE_FD" in env:
            lease.append(int(env["HPML_WORK_LEASE_FD"]))
        snapshot = json.loads((root / "teacher-snapshot.json").read_text())
        release = load_catalog()["models"][method]
        gate(gates, method, snapshot["revision"], release["revision"])
        names = ("qualify_development_serving.py", "released_development.py", "released_accounting.py",
                 "released_peagle_scheduler.py", "qualify_released.py", "acquire_released.py", "released_qwen3_8b.json")
        packages = {name: version(name) for name in ("vllm", "transformers", "torch", "speculators")}
        identity = {"method": method, "target_revision": snapshot["revision"], "draft_revision": release["revision"],
                    "native_comparison_sha256": digest(gates / method / "comparison.json"),
                    "driver_sha256": digest(Path(__file__)), "source_commit": source.name,
                    "packages": packages, "patched_build": peagle_build(packages),
                    "inference_sha256": {name: digest(source / "training" / name) for name in names}}
        commands = stages(method, root, gates, output, sys.executable)
        return run_pair(folder, identity, commands, lambda argv: run_child(argv, env, lease, state), state)


if __name__ == "__main__":
    sys.exit(main())
