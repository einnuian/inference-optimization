"""Run reviewed released-model stages in their immutable package root under the allocation lease."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import errno
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
import re
from pathlib import Path
import signal
import socket
import subprocess
import sys

from ..acquire_released import CATALOG, load_catalog, write_record
from ..qualify_released import PROMPTS, CAP, check_rows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stages(method, root, output, python):
    base=[str(python),"-m","training.qualify_released"]
    tail=["--method",method,"--root",str(root),"--output",str(output)]
    return [base+[stage]+tail for stage in ("ar","draft","compare")]


def pinned_environment(source):
    if Path.cwd().resolve()!=source or Path(__file__).resolve().parents[2]!=source:
        raise ValueError("The worker and imported wrapper must use the same immutable source root")
    return {**os.environ,"PYTHONPATH":str(source),"PYTHONNOUSERSITE":"1","PYTHONDONTWRITEBYTECODE":"1",
            "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","VLLM_NO_USAGE_STATS":"1"}


@contextmanager
def rendezvous(root, env, ports=range(29510,29574)):
    """Hold a node-specific TCP rendezvous slot across the native evaluator and its children."""
    directory=root/"qualification"/".rendezvous"/socket.gethostname()
    directory.mkdir(parents=True,exist_ok=True)
    for port in ports:
        with (directory/str(port)).open("a") as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as probe:
                try:
                    probe.bind(("127.0.0.1",port))
                except OSError as exc:
                    if exc.errno==errno.EADDRINUSE:
                        continue
                    raise
            os.set_inheritable(lock.fileno(),True)
            yield {**env,"MASTER_ADDR":"127.0.0.1","MASTER_PORT":str(port),
                   "HPML_MASTER_PORT_FD":str(lock.fileno())}
            return
    raise RuntimeError("The node has no available TCP rendezvous slots")


def run_child(argv,env,lease,stop):
    if stop["signal"]:
        return 75
    proc=subprocess.Popen(argv,env=env,pass_fds=tuple(lease),start_new_session=True)
    stop["child"]=proc
    try:
        if stop["signal"]:
            terminate(proc)
        code=proc.wait()
    finally:
        stop["child"]=None
    return 75 if stop["signal"] else code


def terminate(proc):
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError:
            pass


def identity(method, root, source):
    snap=json.loads((root/"teacher-snapshot.json").read_text())
    release=load_catalog()["models"][method]
    draft=root/"released-checkpoints"/(method+".json")
    draft_receipt=json.loads(draft.read_text())
    if (snap["model_id"]!="Qwen/Qwen3-8B" or draft_receipt["revision"]!=release["revision"]
            or draft_receipt["status"]!="verified" or draft_receipt["id"]!=release["id"]):
        raise ValueError("Teacher or released drafter belongs to a different registration")
    acquired=json.loads((root/"teacher-acquisition.json").read_text())
    if acquired["status"]!="passed" or acquired["revision"]!=snap["revision"]:
        raise ValueError("The frozen teacher acquisition is incomplete")
    cpu_sha=None
    if method in {"peagle","dflash-author"}:
        cpu_path=root/"released-runtime-checks"/(method+".json")
        cpu=json.loads(cpu_path.read_text())
        if cpu["status"]!="passed" or cpu["method"]!=method or cpu["model_revision"]!=release["revision"]:
            raise ValueError("CPU release runtime has not qualified this snapshot")
        cpu_sha=digest(cpu_path)
    modules=source/"training"
    packages=("torch","transformers","vllm","speculators") if method=="peagle" else ("torch","transformers")
    return {"method":method,"target_revision":snap["revision"],"draft_revision":release["revision"],
            "catalog_sha256":digest(CATALOG),"qualifier_sha256":digest(modules/"qualify_released.py"),
            "versions":{k:version(k) for k in packages},"cap":CAP,"prompts":list(PROMPTS),"temperature":0.,
            "snapshot_sha256":digest(root/"teacher-snapshot.json"),"draft_receipt_sha256":digest(draft),
            "cpu_runtime_sha256":cpu_sha,"wrapper_sha256":digest(Path(__file__)),"python":str(Path(sys.executable).absolute())}


def validate(stage, folder, expected):
    if stage=="compare":
        path=folder/"comparison.json"
        receipt=json.loads(path.read_text())
        paths=[folder/(s+".json") for s in ("ar","draft")]
        ar,dr=[json.loads(p.read_text()) for p in paths]
        check_rows(ar,dr)
        if receipt["status"]!="passed" or receipt["identity"]!=ar["identity"] or receipt["rows_sha256"]!=[digest(p) for p in paths]:
            raise ValueError("Parity comparison does not bind both native outputs")
    else:
        path=folder/(stage+".json")
        record=json.loads(path.read_text())
        if record["stage"]!=stage or any(record["identity"].get(k)!=expected[k] for k in (
               "method","target_revision","draft_revision","catalog_sha256","qualifier_sha256",
               "versions","cap","prompts","temperature")):
            raise ValueError("Parity stage identity changed")
        rows=record["outputs"]
        if len(rows)!=len(PROMPTS) or any(r["prompt"]!=p or not r["prompt_ids"] or not 0<len(r["completion_ids"])<=CAP
                for r,p in zip(rows,PROMPTS)):
            raise ValueError("Incomplete parity samples")
        if stage=="draft" and not record["evidence"]["seven_observed"]:
            raise ValueError("Seven-proposal draft evidence is required")
    return digest(path)


def sequence(commands,folder,expected,execute,stop):
    folder.mkdir(parents=True,exist_ok=True)
    state_file=folder/"sequence.json"
    record={"identity":expected,"completed":{}}
    if state_file.exists():
        record=json.loads(state_file.read_text())
        if record["identity"]!=expected:
            raise ValueError("The input, code or runtime changed since the preceding attempt")
    for stage,argv in zip(("ar","draft","compare"),commands):
        if stop["signal"]:
            return 75
        if stage in record["completed"]:
            if validate(stage,folder,expected)!=record["completed"][stage]:
                raise ValueError("A previously completed parity artifact changed")
            continue
        rc=execute(argv)
        if rc:
            return rc
        record["completed"][stage]=validate(stage,folder,expected)
        write_record(state_file,record)
    return 75 if stop["signal"] else 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("parity","development"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--gates",type=Path)
    p.add_argument("--method",choices=list(load_catalog()["models"]))
    args=p.parse_args()
    source=Path.cwd().resolve()
    if source.parent!=args.root.resolve()/"source-releases" or not re.fullmatch(r"[a-f0-9]{40}",source.name):
        raise ValueError("Use the full immutable source-release directory named in the descriptor")
    with rendezvous(args.root.resolve(), pinned_environment(source)) as env:
        return execute_unit(args,source,env,p)


def execute_unit(args,source,env,parser):
    if args.stage=="development":
        if not args.gates:
            parser.error("Development requires the passing parity directory")
        command=[sys.executable,"-m","training.cluster.run_released_development","--root",str(args.root.resolve()),
                 "--gates",str(args.gates.resolve()),"--output",str(args.output.resolve())]
        os.execve(sys.executable,command,env)
    if not args.method:
        parser.error("Parity requires a method")
    root, output=args.root.resolve(),args.output.resolve()
    folder=output/args.method
    folder.mkdir(parents=True,exist_ok=True)
    state={"signal":None,"child":None}
    def interrupted(signum,frame):
        state["signal"]=signum
        terminate(state["child"])
    for sig in (signal.SIGUSR1,signal.SIGTERM):
        signal.signal(sig,interrupted)
    lease=[int(env[key]) for key in ("HPML_WORK_LEASE_FD","HPML_MASTER_PORT_FD") if key in env]
    with (folder/".parity.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lease.append(lock.fileno())
        return sequence(stages(args.method,root,output,sys.executable),folder,identity(args.method,root,source),
                        lambda argv:run_child(argv,env,lease,state),state)


if __name__=="__main__":
    sys.exit(main())
