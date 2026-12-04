"""Build inactive worker descriptors for an exact committed source release."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


def worker_module(checkout):
    path=(checkout/"training/cluster/job_worker.py").resolve()
    sys.path.insert(0,str(checkout.resolve()))
    from training.cluster import job_worker
    if Path(job_worker.__file__).resolve()!=path:
        raise ValueError("Queue tools were imported from another source checkout")
    return job_worker


def source_hashes(checkout, revision, commands, assets, worker):
    needed=set()
    roots=[checkout]
    for argv in commands:
        entry,search=worker.entrypoint(argv,checkout)
        needed.add(entry)
        roots+=search
        for parent in entry.parents:
            if parent==checkout:
                break
            if (parent/"__init__.py").is_file():
                needed.add(parent/"__init__.py")
    todo=list(needed)
    while todo:
        path=todo.pop()
        for dep in worker.local_dependencies(path,roots):
            if dep not in needed:
                needed.add(dep)
                todo.append(dep)
    needed.update(checkout/p for p in assets)
    out={}
    for path in sorted(needed):
        name=str(path.relative_to(checkout))
        data=path.read_bytes()
        committed=subprocess.check_output(["git","-C",str(checkout),"show",f"{revision}:{name}"])
        if data!=committed:
            raise ValueError(f"Working file differs from the immutable release: {name}")
        out[name]=hashlib.sha256(data).hexdigest()
    return out


def render(checkout,root,revision,output):
    worker=worker_module(checkout)
    sys.path.insert(0,str(checkout))
    from training.cluster.run_released_queue import stages
    from training.released_development import METHODS
    from training.released_accounting import schedule
    release=root/"source-releases"/revision
    gates=root/"qualification/released-v1"
    development=root/"measurements/released-dev32-v1"
    baseline=str(root/"envs/baselines-torch291-cu126/bin/python")
    runners={"peagle":str(root.parent/"envs/hspec-cu129-py313/bin/python"),
             "dflash-author":str(root/"envs/author-dflash-cu124-py310/bin/python")}
    assets=["training/released_qwen3_8b.json"]
    def descriptor(stem,argv,children,assets,prerequisites):
        hashes=source_hashes(checkout,revision,[argv,*children],assets,worker)
        unit={"id":stem,"source_commit":revision,"cwd":str(release),"argv":argv,"resume_argv":argv,
              "source_hashes":hashes,"child_argvs":children,"prerequisites":prerequisites,
              "reviewer":None,"review_status":"candidate"}
        # Exercise the actual verifier with equivalent local paths before serializing the candidate.
        worker.verify({**unit,"cwd":str(checkout),"reviewer":"gpt-6.2-astra","review_status":"passed"})
        raw=json.dumps(unit,indent=2)+"\n"
        path=output/(stem+".candidate.json")
        if path.exists() and path.read_text()!=raw:
            raise ValueError("Choose a new candidate directory for a different source release")
        path.write_text(raw)
    prefix=[baseline,"-m","training.cluster.run_released_queue"]
    for i,method in enumerate(METHODS,1):
        python=runners.get(method,baseline)
        cmd=[python,*prefix[1:],"parity","--method",method,"--root",str(root),"--output",str(gates)]
        ready=["teacher-acquisition.json","released-checkpoints/"+method+".json"]
        if method in runners:
            ready+=["released-runtime-checks/"+method+".json"]
        descriptor(f"020-{i}-parity-{method}-{revision[:8]}",cmd,stages(method,root,gates,python),assets,ready)
    cmd=[*prefix,"development","--root",str(root),"--gates",str(gates),"--output",str(development)]
    driver=[baseline,"-m","training.cluster.run_released_development",*cmd[4:]]
    children=[driver,[baseline,"-m","training.released_development","device-uuid"]]
    jobs=[("audit",0,k,"draft") for k in METHODS]+[("timed",r,k,a) for r,k,a in schedule(list(METHODS))]
    for stage,r,k,arm in jobs:
        children.append([runners.get(k,baseline),"-m","training.released_development",stage,"--root",str(root),
                         "--gates",str(gates),"--output",str(development),"--method",k,"--arm",arm,"--repeat",str(r)])
    # vLLM imports the diagnostic scheduler using a configured dotted name.
    assets+=["training/released_dev32.json","training/released_peagle_scheduler.py"]
    descriptor(f"030-released-dev32-{revision[:8]}",cmd,children,assets,
               [str(gates/k/"comparison.json") for k in METHODS])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkout",required=True,type=Path)
    p.add_argument("--revision",required=True)
    p.add_argument("--training-root",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}",args.revision) or not args.training_root.is_absolute():
        p.error("Pass an exact full Git commit and absolute remote training root")
    output=args.output.resolve()
    if output.name=="queue":
        p.error("Use an inactive candidate directory outside the live queue")
    output.mkdir(parents=True,exist_ok=True)
    render(args.checkout.resolve(),args.training_root,args.revision,output)


if __name__=="__main__":
    main()
