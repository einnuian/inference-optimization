"""Build inactive training DAG descriptors from reviewed data and kernel descriptors."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace


def graph(root, revision):
    from training.cluster.unattended_training import NATIVE, PILOT, TARGET, setting
    from training.qualify_h100 import trainer_args
    tag = revision[:8]
    qual = root/"qualification/training-v2"
    base = str(root/"envs/baselines-torch291-cu126/bin/python")
    reserve = str(root.parent/"envs/team-peagle-cu124-py310/bin/python")
    screened, audit, ready = ["data-"+s+"-"+tag for s in ("10k-screen","qualification-audit","qualification-select")]
    target = {"path":"teacher-acquisition.json","fields":{"status":"passed","revision":TARGET}}
    gates, units = {}, []
    # Bounds cover coexisting old/new FP32 Adam state, candidates and metrics per active unit.
    reserve_gib = {"eagle3":32,"peagle":64,"dflash":56,"dspark":64,"b":48}
    def file(path, **fields):
        return {"path":str(path.relative_to(root)), "fields":fields}
    def add(name, lane, args, deps, produces, *, priority, size=1, children=(), needs=()):
        uid = "training-"+name+"-"+tag
        units.append(dict(id=uid, lane=lane, argv=list(map(str,args)), priority=priority,
                          requires_units=deps, requires_files=[target,*needs], produces=produces,
                          min_free_bytes=size*1024**3, child_argvs=[list(map(str,c)) for c in children]))
        return uid
    def command(python,action,arm,*extra):
        return [python,"-m","training.cluster.unattended_training",action,"--root",root,"--arm",arm,*extra]
    for method in (*NATIVE,"b"):
        python = reserve if method=="b" else base
        previous = None
        for stage in ("step","restart","window"):
            args=command(python,"qualify",method,"--stage",stage)
            deps=([ready] if method=="b" else [ready,"001-native-kernels-v1"]) if stage=="step" else [previous]
            name=f"{stage}-{method}"
            children=[[python,"-m","training.qualification_probe","allocation"]]
            if stage=="window":
                children.append([python,"-m","training.profile_training_window","--method",method,
                                 "--teacher-snapshot",root/"teacher-snapshot.json","--deepspec-root",root/"sources/deepspec",
                                 "--material",qual/"real-turns.jsonl"])
            else:
                full=method in ("dflash","dspark")
                run=qual/("short-"+method+("-native512" if full else ""))
                checkpoint=run/("checkpoint.pt" if method=="b" else "latest.pt")
                children.append([python,"-m","training.qualification_probe","checkpoint",method,checkpoint])
                sub=trainer_args(SimpleNamespace(root=root,method=method),2 if stage=="restart" else 1,
                                 full,qual/"real-turns.jsonl",run)
                children.append([python,*sub])
                if method=="b" and stage=="step" and "--resume" not in sub:
                    children.append([python,*sub,"--resume"])
            fields={"status":"passed","identity.teacher_revision":TARGET,"identity.method":method,
                    "identity.stage":stage,"gpu.visible_devices":1}
            if stage!="window":
                fields["result.state.checkpoint_step"]=2 if stage=="restart" else 1
            previous=add(name,"gpu",args,deps,[file(qual/(name+".passed.json"),**fields)],
                         priority=10 if stage=="step" else 12,size=reserve_gib[method] if stage!="window" else 1,
                         children=children,needs=[] if method=="b" else [file(root/"qualification/training-v1/kernels.passed.json",
                             status="passed",**{"identity.teacher_revision":TARGET})])
        gates[method]=previous
    refresh={}
    for cap in (8,32,128):
        refresh[cap]=[]
        for case in ("window","real"):
            data=qual/"generation" if case=="window" else root/"data/screened-v1/10k"
            args=[reserve,"-m","training.qualify_refresh_warmup","--case",case,"--anchors",cap,
                  "--generation",data,"--qualification-dir",qual,"--teacher-snapshot",root/"teacher-snapshot.json"]
            name=f"refresh-{case}-a{cap}"
            out=file(qual/(name+".passed.json"),status="passed",visible_devices=1,
                     **{"identity.teacher_revision":TARGET,"identity.anchors":cap,"identity.case":case})
            refresh[cap].append(add(name,"gpu",args,[audit if case=="window" else screened,gates["b"]],[out],priority=18))
    for arm in (*NATIVE,*PILOT):
        native=arm in NATIVE
        python=base if native else reserve
        _,run=setting(root,arm)
        deps=[screened,gates[arm if native else "b"]]
        if arm.startswith("b-a"):
            deps+=refresh[int(arm[3:])]
        elif arm=="b-forced1":
            deps+=refresh[8]
        trained=add("pilot-"+arm,"gpu",command(python,"pilot",arm),deps,
                    [file(run/"training-complete.json",status="passed",arm=arm,teacher_revision=TARGET)],
                    priority=22 if arm not in ("b-forced1","b-proposal1") else 30,
                    size=reserve_gib[arm if native else "b"])
        measured_method = arm if native else "b"
        timing = [{"path":str((qual/(stage+"-"+measured_method+".passed.json")).relative_to(root)),
                   "field":"result.optimizer_step.gpu_training_timing.0.training_step_wall_seconds",
                   "multiplier":1024, "padding_seconds":600} for stage in ("step","restart")]
        if arm.startswith("b-a") or arm=="b-forced1":
            cap=int(arm[3:]) if arm.startswith("b-a") else 8
            timing.append({"path":str((qual/f"refresh-real-a{cap}.passed.json").relative_to(root)),
                           "field":"updates.0.seconds","multiplier":1024,"padding_seconds":600})
        units[-1].update(min_remaining_seconds=3600,walltime_estimates=timing)
        if native:
            continue
        planned=add("plan-"+arm,"cpu",command(python,"plan",arm),[trained],
                    [file(run/"selection-plan.json",teacher_revision=TARGET,turns_per_law=128)],priority=26)
        laws=[]
        for law in ("greedy","stochastic"):
            child=[python,"-m","training.cluster.planned_selection_child","--plan",run/"selection-plan.json","--law",law]
            laws.append(add(law+"-"+arm,"gpu",command(python,law,arm),[planned],
                            [file(run/("selection-"+law)/"completed-law.json",status="passed")],
                            priority=35,children=[child]))
        add("select-"+arm,"cpu",command(python,"select",arm),laws,[file(run/"selected-checkpoint.json")],priority=27)
    diagnostic=[reserve,"-m","training.profile_reserve_scales","--rows",qual/"generation/turns.jsonl",
                "--teacher-snapshot",root/"teacher-snapshot.json","--output",qual/"initial-feature-scales.json"]
    add("feature-scales","gpu",diagnostic,[audit],[file(qual/"initial-feature-scales.json",status="passed",
        visible_devices=1,teacher_revision=TARGET)],priority=140)
    return units


def render(checkout,root,revision,external,destination):
    sys.path.insert(0,str(checkout))
    from tools.build_data_units import approved_ref
    from tools.build_released_units import source_hashes
    from training.cluster import job_worker as worker
    refs={unit["id"]:approved_ref(unit) for unit in external}
    @lru_cache(maxsize=None)
    def hashes(modules):
        return source_hashes(checkout,revision,[["python","-m",m] for m in modules],
                             ["training/peagle_qwen3_8b_config.json","training/b_pilot_protocol.toml"],worker)
    for spec in graph(root,revision):
        commands=[spec["argv"],*spec["child_argvs"]]
        modules=tuple(sorted({cmd[2] for cmd in commands}))
        unit={**spec,"requires_units":[refs[name] for name in spec["requires_units"]],
              "cwd":str(root/"source-releases"/revision),"source_commit":revision,"source_hashes":hashes(modules),
              "resume_argv":spec["argv"],"reviewer":None,"review_status":"candidate"}
        worker.verify({**unit,"cwd":str(checkout),"reviewer":"gpt-6.2-astra","review_status":"passed"})
        path=destination/(unit["id"]+".candidate.json")
        data=json.dumps(unit,indent=2)+"\n"
        if path.exists() and path.read_text()!=data:
            raise ValueError(f"Existing candidate descriptor differs: {path}")
        path.write_text(data)
        refs[unit["id"]]=approved_ref(unit)
    return refs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("checkout","training-root","data-descriptors","kernel-descriptor","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--revision",required=True)
    a=p.parse_args()
    if not re.fullmatch("[0-9a-f]{40}",a.revision) or not a.training_root.is_absolute() or a.output.name=="queue":
        p.error("Use an exact release, absolute training root and inactive output directory")
    a.output.mkdir(parents=True,exist_ok=True)
    names=["qualification-audit","qualification-select","10k-screen"]
    paths=[a.data_descriptors/("data-"+n+"-"+a.revision[:8]+".candidate.json") for n in names]
    kernel=json.loads(a.kernel_descriptor.read_bytes())
    if kernel.get("id")!="001-native-kernels-v1" or (kernel.get("review_status"),kernel.get("reviewer"))!=("passed","gpt-6.2-astra"):
        raise ValueError("The original reviewed native-kernel unit is required")
    render(a.checkout.resolve(),a.training_root,a.revision,[kernel,*(json.loads(p.read_bytes()) for p in paths)],a.output)


if __name__=="__main__":
    main()
