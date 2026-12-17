"""Build the duration pilots, six-way paired decision and conditionally admitted 100K controls."""
import argparse
import json
from pathlib import Path
import re
import sys
from functools import lru_cache


def specs(root,revision,pilot_source,data_source):
    from training.cluster.reserve_study import ARMS
    tag=revision[:8]
    py=str(root.parent/"envs/team-peagle-cu124-py310/bin/python")
    target="b968826d9c46dd6066d109eabc6255188de91218"
    teaching={"path":"teacher-acquisition.json","fields":{"status":"passed","revision":target}}
    units=[]
    def add(name,stage,argv,deps,receipt,fields,*,priority=42,storage=1,children=(),needs=(),hours=False,timing=()):
        x=dict(id="duration-"+name+"-"+tag,lane=stage,priority=priority,argv=list(map(str,argv)),
               child_argvs=[list(map(str,cmd)) for cmd in children],requires_units=deps,requires_files=[teaching,*needs],
               produces=[{"path":receipt,"fields":fields}],min_free_bytes=storage*1024**3)
        if hours:
            x.update(min_remaining_seconds=3600,walltime_estimates=list(timing))
        units.append(x)
        return x["id"]
    quals="qualification/training-v2/"
    def estimate(path,field):
        return {"path":path,"field":field,"multiplier":1024,"padding_seconds":600}
    timing=[estimate(quals+"restart-b.passed.json","result.optimizer_step.gpu_training_timing.0.training_step_wall_seconds")]
    trained=[]
    for cap in (8,32,128):
        cmd=[py,"-m","training.cluster.duration_pilot","--root",root,"--cap",cap,"--pilot-source",pilot_source]
        prior=f"training-pilot-b-a{cap}-{pilot_source[:8]}"
        trained.append(add(f"warm2-a{cap}","gpu",cmd,[prior],f"study-v1/10k/b-a{cap}-w2-s42/training-complete.json",
                           {"status":"passed","teacher_revision":target,"arm":f"b-a{cap}-w2"},storage=48,hours=True,
                           timing=timing+[estimate(quals+f"refresh-real-a{cap}.passed.json","updates.0.seconds")]))
    base=[py,"-m","training.cluster.curriculum_gate"]
    common=["--root",str(root),"--pilot-source",pilot_source,"--duration-source",revision]
    path="study-v1/10k/cross-duration/"
    timing_laws=[f"training-{law}-b-a{cap}-{pilot_source[:8]}" for cap in (8,32,128) for law in ("greedy","stochastic")]
    planned=add("plan","cpu",base+["plan"]+common,[*trained,*timing_laws],path+"plan.json",{"duration_source":revision,"comparison":"duration"})
    units[-1]["produces"].append({"path":path+"panel-admission.json","fields":{"status":"passed"}})
    laws=[]
    for axis in ("before","after","terminal"):
        for law in ("greedy","stochastic"):
            tail=common+["--axis",axis,"--law",law]
            sub=base+["measure"]+tail
            name=axis+"-"+law
            laws.append(add(name,"gpu",base+["law"]+tail,[planned],path+name+"/completed-law.json",{"status":"passed"},
                            children=[sub],priority=44,hours=True,
                            timing=[{"path":path+"panel-admission.json","field":f"axes.{axis}.{law}.required_seconds",
                                     "multiplier":1,"padding_seconds":0}]))
    decision=add("decision","cpu",base+["decision"]+common,laws,path+"decision.json",
                 {"status":"measured","duration_decision":"paired_one_and_two_passes"},priority=42)
    eligible={"path":path+"decision.json","fields":{"status":"measured","cap_decision":"eligible",
              "duration_decision":"paired_one_and_two_passes"}}
    selected_path=path+"100k-recipe.json"
    frozen=add("freeze","cpu",[py,"-m","training.cluster.reserve_study","freeze","--root",root],[decision],
               selected_path,{"status":"passed","target_revision":target},needs=[eligible],priority=43)
    for arm,(mode,states) in ARMS.items():
        qpath=quals+"architecture-"+arm+".passed.json"
        deps=[frozen,"data-100k-screen-"+data_source[:8]]
        if arm!="recurrent16":
            cmd=[py,"-m","training.profile_training_window","--method","b","--teacher-snapshot",root/"teacher-snapshot.json",
                 "--deepspec-root",root/"sources/deepspec","--material",root/quals/"real-turns.jsonl",
                 "--b-mode",mode,"--b-states",states,"--receipt",root/qpath]
            tested=add("window-"+arm,"gpu",cmd,[frozen],qpath,{"status":"passed","identity.mode":mode,"identity.states":states},
                       needs=[eligible],priority=46)
            deps.append(tested)
        run=f"study-v1/100k/b-{arm}-s42/"
        shared=[py,"-m","training.cluster.reserve_study"]
        tail=["--root",root,"--arm",arm]
        complete=add("100k-"+arm,"gpu",shared+["train"]+tail,deps,run+"training-complete.json",
                     {"status":"passed","teacher_revision":target,"rung":"100k","arm":arm},
                     storage=80,needs=[eligible],priority=47,hours=True,
                     timing=[{"path":selected_path,"field":"slowest_selected_pilot_update_seconds","multiplier":2,"padding_seconds":600}])
        sp=add("100k-plan-"+arm,"cpu",shared+["plan"]+tail,[complete],run+"selection-plan.json",
               {"teacher_revision":target,"turns_per_law":128},priority=48)
        units[-1]["produces"].append({"path":run+"panel-admission.json","fields":{"status":"passed"}})
        panels=[]
        for law in ("greedy","stochastic"):
            child=[py,"-m","training.cluster.planned_selection_child","--plan",root/run/"selection-plan.json","--law",law]
            panels.append(add("100k-"+law+"-"+arm,"gpu",shared+[law]+tail,[sp],
                              run+"selection-"+law+"/completed-law.json",{"status":"passed"},children=[child],priority=49,hours=True,
                              timing=[{"path":run+"panel-admission.json","field":f"axes.terminal.{law}.required_seconds",
                                       "multiplier":1,"padding_seconds":0}]))
        add("100k-select-"+arm,"cpu",shared+["select"]+tail,panels,run+"selected-checkpoint.json",{},priority=49)
    return units


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("checkout","training-root","output","screen-descriptor"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--revision",required=True)
    p.add_argument("--pilot-descriptor",type=Path,required=True,action="append")
    a=p.parse_args()
    if not re.fullmatch("[a-f0-9]{40}",a.revision) or not a.training_root.is_absolute() or a.output.name=="queue":
        p.error("Provide an exact immutable revision, cluster root and inactive output directory")
    checkout=a.checkout.resolve()
    sys.path.insert(0,str(checkout))
    from tools.build_data_units import approved_ref
    from tools.build_released_units import source_hashes
    from training.cluster import job_worker
    originals=[json.loads(path.read_bytes()) for path in a.pilot_descriptor]
    data=json.loads(a.screen_descriptor.read_bytes())

    if len(originals)!=3 or len({u["source_commit"] for u in originals})!=1:
        raise ValueError("Provide the original cap 8, 32 and 128 pilot descriptors")
    laws=[]
    for origin,document in zip(a.pilot_descriptor,originals):
        for law in ("greedy","stochastic"):
            name=document["id"].replace("training-pilot-","training-"+law+"-",1)+".candidate.json"
            laws.append(json.loads((origin.parent/name).read_bytes()))
    refs={u["id"]:approved_ref(u) for u in [data,*laws,*originals]}
    a.output.mkdir(exist_ok=True,parents=True)
    @lru_cache(maxsize=None)
    def hashes(modules):
        return source_hashes(checkout,a.revision,[["python","-m",m] for m in modules],
                             ["training/b_pilot_protocol.toml","training/peagle_qwen3_8b_config.json"],job_worker)
    for spec in specs(a.training_root,a.revision,originals[0]["source_commit"],data["source_commit"]):
        mods=tuple(sorted({a[2] for a in [spec["argv"],*spec["child_argvs"]]}))
        unit={**spec,"source_commit":a.revision,"cwd":str(a.training_root/"source-releases"/a.revision),
              "source_hashes":hashes(mods),"reviewer":None,"review_status":"candidate","resume_argv":spec["argv"],
              "requires_units":[refs[k] for k in spec["requires_units"]]}
        job_worker.verify({**unit,"cwd":str(checkout),"reviewer":"gpt-6.2-astra","review_status":"passed"})
        path=a.output/(unit["id"]+".candidate.json")
        raw=json.dumps(unit,indent=2)+"\n"
        if path.exists() and path.read_text()!=raw:
            raise ValueError("Refusing to replace a different duration study descriptor")
        path.write_text(raw)
        refs[unit["id"]]=approved_ref(unit)


if __name__=="__main__":
    main()
