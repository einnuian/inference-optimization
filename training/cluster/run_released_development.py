"""Execute the fixed development schedule within an existing one-H100 worker allocation."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from uuid import UUID

from training.released_development import METHODS, read_panel
from training.released_accounting import schedule


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","gates","output"):
        p.add_argument("--"+key,required=True,type=Path)
    args=p.parse_args()
    root=args.root.resolve()
    py={"peagle":root.parent/"envs/hspec-cu129-py313/bin/python",
        "dflash-author":root/"envs/author-dflash-cu124-py310/bin/python"}
    baseline=root/"envs/baselines-torch291-cu126/bin/python"
    args.output.mkdir(parents=True,exist_ok=True)
    read_panel()
    stopping=[]
    process=None
    def stop(signum,frame):
        stopping.append(signum)
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid,signal.SIGTERM)
            except ProcessLookupError:
                pass
    signal.signal(signal.SIGUSR1,stop)
    signal.signal(signal.SIGTERM,stop)
    args.output=args.output.resolve()
    with (args.output/".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        os.set_inheritable(lock.fileno(),True)
        fds=[lock.fileno()]
        for key in ("HPML_WORK_LEASE_FD","HPML_MASTER_PORT_FD"):
            if os.environ.get(key):
                fds.append(int(os.environ[key]))
        gpu_uuid=None
        # Preserve finished pairs across allocations. Restart an orphaned half-pair on the new GPU.
        for repeat in range(3):
            for method in METHODS:
                paths=[args.output/f"timed-{repeat}-{method}-{arm}" for arm in ("ar","draft")]
                complete=[path for path in paths if (path/"cell.json").is_file()]
                if len(complete)==1:
                    if gpu_uuid is None:
                        # The probe exits and releases its CUDA context before any measured child starts.
                        argv=[str(baseline),"-m","training.released_development","device-uuid"]
                        process=subprocess.Popen(argv,stdout=subprocess.PIPE,text=True,pass_fds=tuple(fds),
                                                 start_new_session=True)
                        if stopping:
                            stop(stopping[-1],None)
                        out,_=process.communicate()
                        rc=process.returncode
                        process=None
                        if stopping:
                            return 75
                        if rc:
                            return rc
                        gpu_uuid=str(UUID(out.strip()))
                    old=json.loads((complete[0]/"cell.json").read_text())["identity"]
                    if old["gpu_uuid"]!=gpu_uuid:
                        for path in paths:
                            if path.exists():
                                path.rename(args.output/(path.name+f"-earlier-device-{time.time_ns()}"))
        steps=[("audit",0,m,"draft") for m in METHODS]
        steps.extend(("timed",r,m,a) for r,m,a in schedule(list(METHODS)))
        history=args.output/"schedule.jsonl"
        for stage,r,m,a in steps:
            if stopping:
                return 75
            # A completed cell still validates immutable data and software using its own environment.
            argv=[str(py.get(m,baseline)),"-m","training.released_development",stage,
                  "--root",str(root),"--gates",str(args.gates.resolve()),"--output",str(args.output),
                  "--method",m,"--arm",a,"--repeat",str(r)]
            process=subprocess.Popen(argv,pass_fds=tuple(fds),start_new_session=True)
            rc=process.wait()
            process=None
            if stopping:
                return 75
            if rc:
                return rc
            with history.open("a") as dst:
                manifest=args.output/f"{stage}-{r}-{m}-{a}"/"cell.json"
                print(json.dumps({"stage":stage,"repeat":r,"method":m,"arm":a,
                                  "cell_sha256":hashlib.sha256(manifest.read_bytes()).hexdigest()}),file=dst,flush=True)
        from training.summarize_released_development import summary
        from training.acquire_released import write_record
        write_record(args.output/"summary.json",summary(args.output))
    return 0


if __name__=="__main__":
    sys.exit(main())
