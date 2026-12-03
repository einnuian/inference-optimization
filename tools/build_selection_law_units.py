"""Prepare two inactive worker descriptors from the completed study’s signed CPU selection plan."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

from build_released_units import source_hashes, worker_module


def commands(plan, root, remote_plan, revision, plan_sha):
    laws = ("greedy","stochastic")
    select = plan["select_python_arguments"]
    if select[:3] != ["-m","training.select_reserve_checkpoint","select"] or plan["laws"] != list(laws):
        raise ValueError("Expected the registered two-law checkpoint selection plan")
    run = Path(select[select.index("--run")+1])
    export = Path(select[select.index("--selection")+1])
    teacher = root/"teacher-snapshot.json"
    if not all(p.is_absolute() for p in (root,run,export,remote_plan)):
        raise ValueError("Use absolute cluster paths for the training root, study, selection export and plan")
    weights = plan["checkpoint_sha256"]
    if (not weights or len(weights) != plan["candidates"] or set(weights) != set(plan["candidate_order"])
            or any(not re.fullmatch(r"step-\d+",k) or not re.fullmatch("[a-f0-9]{64}",h) for k,h in weights.items())
            or plan["repetitions_per_law"] != max(2,len(weights)) or plan["turns_per_law"] < 1):
        raise ValueError("The plan must register every eligible checkpoint, turn count and complete rotation")
    python = plan["evaluation_python"]
    if not Path(python).is_absolute() or set(plan["evaluation_runtime"]) != {"torch","transformers"}:
        raise ValueError("The plan must register its qualified Experiment 2 interpreter and trained runtime")
    for i, law in enumerate(laws):
        child = plan["python_arguments"][i]
        if (child[:4] != ["-m","training.measure_reserve_candidates","--compare","curriculum"]
                or child.count("--candidate") != len(weights) or child[child.index("--decode")+1] != law
                or child[child.index("--out")+1] != str(run/("selection-"+law))
                or child[child.index("--teacher-snapshot")+1] != str(teacher)
                or child[child.index("--selection")+1] != str(export)):
            raise ValueError("The CPU plan contains an unexpected evaluator command")
        prefix = [python,"-m","training.cluster.run_selection_law","--root",str(root),"--run",str(run),
                  "--selection",str(export),"--teacher-snapshot",str(teacher),"--plan",str(remote_plan),
                  "--plan-sha256",plan_sha,"--law",law]
        stem = f"070-b-selection-{law}-{plan_sha[:12]}-{revision[:8]}"
        yield stem,prefix,[python,*child]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout","training-root","plan","remote-plan","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--revision",required=True)
    args=p.parse_args()
    if not re.fullmatch("[a-f0-9]{40}",args.revision) or args.output.resolve().name=="queue":
        p.error("Use a full immutable commit and an inactive candidate directory")
    checkout=args.checkout.resolve()
    root,revision=args.training_root,args.revision
    raw=args.plan.read_bytes()
    plan,plan_sha=json.loads(raw),hashlib.sha256(raw).hexdigest()
    worker=worker_module(checkout)
    sys.path.insert(0,str(checkout))
    for name, sha in plan["evaluation_source_sha256"].items():
        if Path(name).name != name or hashlib.sha256((checkout/"training"/name).read_bytes()).hexdigest()!=sha:
            raise ValueError("The reviewed plan requires its exact evaluation sources")
    args.output.mkdir(parents=True,exist_ok=True)
    for stem,argv,child in commands(plan,root,args.remote_plan,revision,plan_sha):
        hashes=source_hashes(checkout,revision,[argv,child],[],worker)
        unit={"id":stem,"source_commit":revision,"cwd":str(root/"source-releases"/revision),"argv":argv,
              "resume_argv":argv,"source_hashes":hashes,"child_argvs":[child],"prerequisites":[str(args.remote_plan)],
              "plan_sha256":plan_sha,"reviewer":None,"review_status":"candidate"}
        worker.verify({**unit,"cwd":str(checkout),"reviewer":"gpt-6.2-astra","review_status":"passed"})
        path=args.output/(stem+".candidate.json")
        value=json.dumps(unit,indent=2)+"\n"
        if path.exists() and path.read_text()!=value:
            raise ValueError("Existing inactive descriptor has different contents")
        path.write_text(value)


if __name__=="__main__":
    main()
