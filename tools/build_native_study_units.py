"""Register 100K training against the already-published pilot and screened-data descriptors."""
import argparse
import json
from pathlib import Path
import re
import sys


def specs(root, revision, pilot_revision, data_revision):
    from training.cluster.unattended_training import NATIVE,TARGET
    base=str(root/"envs/baselines-torch291-cu126/bin/python")
    units=[]
    sizes={"eagle3":32,"peagle":64,"dflash":56,"dspark":64}
    for arm in NATIVE:
        pilot="training-pilot-"+arm+"-"+pilot_revision[:8]
        gate="study-native-"+arm+"-gate-"+revision[:8]
        gate_file="study-v1/gates/native-"+arm+"-100k.json"
        cmd=[base,"-m","training.cluster.study_training"]
        args=["--root",str(root),"--arm",arm,"--pilot-source",pilot_revision]
        fields={"status":"passed","arm":arm,"target_revision":TARGET,"pilot_source":pilot_revision}
        units.append(dict(id=gate,lane="cpu",priority=40,argv=[*cmd,"gate",*args],
                          requires_units=[pilot],requires_files=[],produces=[{"path":gate_file,"fields":fields}],
                          min_free_bytes=1024**3))
        timing=f"qualification/training-v2/restart-{arm}.passed.json"
        units.append(dict(id="study-native-"+arm+"-100k-"+revision[:8],lane="gpu",priority=45,argv=[*cmd,"train",*args],
                          requires_units=[gate,"data-100k-screen-"+data_revision[:8]],
                          requires_files=[{"path":gate_file,"fields":fields},{"path":"teacher-acquisition.json",
                                         "fields":{"revision":TARGET,"status":"passed"}}],
                          produces=[{"path":f"study-v1/100k/{arm}-s42/training-complete.json",
                                     "fields":{"status":"passed","arm":arm,"rung":"100k","teacher_revision":TARGET}}],
                          min_free_bytes=sizes[arm]*1024**3,min_remaining_seconds=3600,
                          walltime_estimates=[{"path":timing,"field":"result.optimizer_step.gpu_training_timing.0.training_step_wall_seconds",
                                               "multiplier":1024,"padding_seconds":600}]))
    return units


def render(checkout,root,revision,data,pilots,output):
    sys.path.insert(0,str(checkout))
    from tools.build_data_units import approved_ref
    from tools.build_released_units import source_hashes
    from training.cluster import job_worker
    from training.cluster.unattended_training import NATIVE
    if len(pilots)!=len(NATIVE) or len({r["source_commit"] for r in pilots})!=1:
        raise ValueError("Provide all four native pilot descriptors from the same source release")
    pilot_revision=pilots[0]["source_commit"]
    refs={u["id"]:approved_ref(u) for u in [data,*pilots]}
    units=specs(root,revision,pilot_revision,data["source_commit"])
    hashes=source_hashes(checkout,revision,[units[0]["argv"]],["training/peagle_qwen3_8b_config.json"],job_worker)
    for spec in units:
        u={**spec,"cwd":str(root/"source-releases"/revision),"source_commit":revision,"source_hashes":hashes,
           "child_argvs":[],"resume_argv":spec["argv"],"requires_units":[refs[x] for x in spec["requires_units"]],
           "reviewer":None,"review_status":"candidate"}
        job_worker.verify({**u,"cwd":str(checkout),"reviewer":"gpt-6.2-astra","review_status":"passed"})
        dest=output/(u["id"]+".candidate.json")
        raw=json.dumps(u,indent=2)+"\n"
        if dest.exists() and dest.read_text()!=raw:
            raise ValueError(f"Existing descriptor differs: {dest}")
        dest.write_text(raw)
        refs[u["id"]]=approved_ref(u)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("checkout","training-root","screen-descriptor","output"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--pilot-descriptor",type=Path,required=True,action="append")
    p.add_argument("--revision",required=True)
    a=p.parse_args()
    if not re.fullmatch("[0-9a-f]{40}",a.revision) or not a.training_root.is_absolute() or a.output.name=="queue":
        p.error("Provide the exact commit, absolute training root and inactive output directory")
    a.output.mkdir(exist_ok=True,parents=True)
    render(a.checkout.resolve(),a.training_root,a.revision,json.loads(a.screen_descriptor.read_bytes()),
           [json.loads(path.read_bytes()) for path in a.pilot_descriptor],a.output)


if __name__=="__main__":
    main()
