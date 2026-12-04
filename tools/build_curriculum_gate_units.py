"""Render the paired Experiment 2 pilot comparisons behind the three completed training arms."""
import argparse
import json
from pathlib import Path
import re
import sys


def specs(root,revision,pilot_source):
    tag=revision[:8]
    cpp=str(root.parent/"envs/team-peagle-cu124-py310/bin/python")
    module=[cpp,"-m","training.cluster.curriculum_gate"]
    common=["--root",str(root),"--pilot-source",pilot_source]
    dest="study-v1/10k/cross-cap/"
    protocol={"path":"teacher-acquisition.json","fields":{"status":"passed","revision":"b968826d9c46dd6066d109eabc6255188de91218"}}
    def unit(name,action,lane,deps,receipt,fields,*,extra=(),children=()):
        return dict(id="curriculum-"+name+"-"+tag,argv=module+[action]+common+list(extra),lane=lane,
                    requires_units=deps,requires_files=[protocol],produces=[{"path":dest+receipt,"fields":fields}],
                    child_argvs=list(children),priority=33 if lane=="cpu" else 38,min_free_bytes=1024**3)
    plan=unit("plan","plan","cpu",["training-pilot-b-a"+str(k)+"-"+pilot_source[:8] for k in (8,32,128)],
              "plan.json",{"pilot_source":pilot_source})
    units=[plan]
    for axis in ("before","after","terminal"):
        for law in ("greedy","stochastic"):
            name=axis+"-"+law
            extra=["--axis",axis,"--law",law]
            units.append(unit(name,"law","gpu",[plan["id"]],name+"/completed-law.json",{"status":"passed"},
                              extra=extra,children=[module+["measure"]+common+extra]))
    units.append(unit("decision","decision","cpu",[u["id"] for u in units[1:]],"decision.json",{"status":"measured"}))
    return units


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("checkout","training-root","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--pilot-descriptor",type=Path,required=True,action="append")
    p.add_argument("--revision",required=True)
    a=p.parse_args()
    if not re.fullmatch("[0-9a-f]{40}",a.revision) or not a.training_root.is_absolute() or a.output.name=="queue":
        p.error("Provide a full immutable revision, absolute training root and inactive output directory")
    sys.path.insert(0,str(a.checkout.resolve()))
    from tools.build_data_units import approved_ref
    from tools.build_released_units import source_hashes
    from training.cluster import job_worker
    pilots=[json.loads(x.read_bytes()) for x in a.pilot_descriptor]
    if len(pilots)!=3 or len({c["source_commit"] for c in pilots})!=1:
        raise ValueError("Provide the original cap 8, 32 and 128 training descriptors")
    a.output.mkdir(parents=True,exist_ok=True)
    refs={q["id"]:approved_ref(q) for q in pilots}
    units=specs(a.training_root,a.revision,pilots[0]["source_commit"])
    hashes=source_hashes(a.checkout.resolve(),a.revision,[units[0]["argv"]],[],job_worker)
    for spec in units:
        u={**spec,"source_commit":a.revision,"cwd":str(a.training_root/"source-releases"/a.revision),
           "source_hashes":hashes,"resume_argv":spec["argv"],"requires_units":[refs[i] for i in spec["requires_units"]],
           "reviewer":None,"review_status":"candidate"}
        job_worker.verify({**u,"cwd":str(a.checkout.resolve()),"reviewer":"gpt-6.2-astra","review_status":"passed"})
        out=a.output/(u["id"]+".candidate.json")
        data=json.dumps(u,indent=2)+"\n"
        if out.exists() and out.read_text()!=data:
            raise ValueError("Refusing to overwrite a different curriculum descriptor")
        out.write_text(data)
        refs[u["id"]]=approved_ref(u)


if __name__=="__main__":
    main()
