"""Qualify optimized vLLM V2 author DFlash and DSpark against their own V2 target runs."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile
from .acquire_released import load_catalog, verify_release, write_record
from .qualify_released import PROMPTS, peagle_build
from .released_accounting import account
from .released_development import Serving, device_uuid, gate, sha

ROUTES={"dflash-author":"dflash","dspark":"dspark"}
CAP=32


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("ar","draft","compare"))
    p.add_argument("--method",required=True,choices=tuple(ROUTES))
    for key in ("root","gates","output"):
        p.add_argument("--"+key,required=True,type=Path)
    args=p.parse_args()
    out=args.output/args.method
    out.mkdir(parents=True,exist_ok=True)
    passed=out/"serving-v2.passed.json"
    passed.unlink(missing_ok=True)
    if args.stage=="compare":
        files=[out/(s+".json") for s in ("ar","draft")]
        ar,dr=[json.loads(p.read_text()) for p in files]
        if ar["identity"]!=dr["identity"] or ar["rows"]!=dr["rows"] or len(ar["rows"])!=len(PROMPTS):
            raise ValueError("Optimized V2 greedy stage IDs or identities differ")
        if not any(r["submitted"]==7 for trace in dr["traces"] for r in trace["rounds"]):
            raise ValueError("V2 did not submit seven proposals")
        write_record(passed,{"status":"passed","identity":ar["identity"],"stage_sha256":[sha(p) for p in files]})
        return
    dest=out/(args.stage+".json")
    dest.unlink(missing_ok=True)
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    import torch
    from transformers import AutoTokenizer
    if torch.cuda.device_count()!=1 or "H100" not in torch.cuda.get_device_name(0):
        raise ValueError("Expose one H100")
    method=args.method
    snap=json.loads((args.root/"teacher-snapshot.json").read_text())
    rel=load_catalog()["models"][method]
    gate(args.gates,method,snap["revision"],rel["revision"])
    receipt=json.loads((args.root/"released-checkpoints"/(method+".json")).read_text())
    draft_path=Path(receipt["path"])
    if verify_release(method,draft_path,rel)!=receipt:
        raise ValueError("Released snapshot changed")
    tok=AutoTokenizer.from_pretrained(snap["path"],local_files_only=True,trust_remote_code=False)
    eos=json.loads((Path(snap["path"])/"generation_config.json").read_text())["eos_token_id"]
    eos=[eos] if isinstance(eos,int) else eos
    packages={k:version(k) for k in ("vllm","transformers","torch","speculators")}
    identity={"method":method,"target_revision":snap["revision"],"draft_revision":rel["revision"],
              "runner":"V2","speculative_method":ROUTES[method],"cap":CAP,"packages":packages,
              "patched_build":peagle_build(packages),"gpu_uuid":device_uuid(),
              "eos":eos,"code_sha256":{n:sha(Path(__file__).with_name(n)) for n in (
                    "qualify_development_serving.py","released_development.py","released_accounting.py",
                    "released_peagle_scheduler.py","qualify_released.py","acquire_released.py","released_qwen3_8b.json")}}
    rows,traces=[],[]
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        audit=args.stage=="draft"
        engine=Serving(args.stage,snap["path"],str(draft_path),eos,Path(tmp)/"events.jsonl" if audit else None,
                       spec_method=ROUTES[method],cap=CAP)
        try:
            for prompt in PROMPTS:
                ids=list(tok.apply_chat_template([{"role":"user","content":prompt}],tokenize=True,
                         return_dict=False,add_generation_prompt=True,enable_thinking=False))
                completion,events=engine.generate(ids,audit)
                if not completion or len(completion)>CAP or (len(completion)<CAP and completion[-1] not in eos):
                    raise ValueError("V2 producer returned invalid output")
                rows.append({"prompt_ids":ids,"completion_ids":completion})
                if audit:
                    traces.append(account(events,completion,eos,CAP))
        finally:
            engine.close()
    write_record(dest,{"identity":identity,"rows":rows,"traces":traces,"stage":args.stage})


if __name__=="__main__":
    main()
