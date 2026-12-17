"""Measure one warmed batch-one released baseline or audit native token decisions on an H100."""
from __future__ import annotations
import argparse
from contextlib import contextmanager, nullcontext
import hashlib
from importlib.metadata import version
import json
import os
import re
import shutil
from pathlib import Path
import socket
import sys
import tempfile
import time
from types import SimpleNamespace
from uuid import UUID

from .acquire_released import CATALOG, checked_source, load_catalog, verify_release, write_record
from .qualify_released import PROMPTS, check_rows, peagle_build
from .released_accounting import account, eager_decisions, schedule

HERE = Path(__file__).resolve().parent
PANEL = HERE / "released_dev32.json"
PANEL_SHA = "4afe1c6d3858ff4f7a69d7cc6a79d00b54f3c10a077dda3a5f83382ae9919c97"
METHODS = ("eagle3","peagle","dflash-author","dflash-deepspec","dspark")
CAP = 2048
SOURCE_FILES = ("released_development.py","released_accounting.py","released_peagle_scheduler.py",
                "qualify_released.py","acquire_released.py",CATALOG.name,PANEL.name)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def device_uuid():
    import torch
    value = str(getattr(torch.cuda.get_device_properties(0),"uuid",""))
    try:
        result = UUID(value.removeprefix("GPU-"))
    except ValueError:
        known = torch.cuda._raw_device_uuid_nvml()
        result = UUID(known[torch.cuda._get_nvml_device_index(0)].removeprefix("GPU-"))
    if result.int == 0:
        raise ValueError("Missing physical CUDA device UUID")
    return str(result)


def read_panel():
    panel = json.loads(PANEL.read_text())
    rows = panel["rows"]
    if (sha(PANEL) != PANEL_SHA or len(rows) != 32 or len({r["id"] for r in rows}) != 32 or
            [r["messages"][0]["content"] for r in rows[-2:]] != list(PROMPTS)):
        raise ValueError("The registered development panel differs")
    for row in rows:
        if hashlib.sha256(row["messages"][0]["content"].encode()).hexdigest() != row["text_sha256"]:
            raise ValueError(f"Prompt digest mismatch: {row['id']}")
    return rows


def gate(root, method, target_revision, draft_revision):
    folder = root/method
    receipt = json.loads((folder/"comparison.json").read_text())
    paths = [folder/(key+".json") for key in ("ar","draft")]
    ar, draft = [json.loads(path.read_text()) for path in paths]
    check_rows(ar,draft)
    identity = ar["identity"]
    if (receipt["status"] != "passed" or receipt["identity"] != identity or
        receipt["rows_sha256"] != [sha(p) for p in paths] or identity["method"] != method or
        identity["target_revision"] != target_revision or identity["draft_revision"] != draft_revision or
        identity["catalog_sha256"] != sha(CATALOG) or identity["qualifier_sha256"] != sha(HERE/"qualify_released.py")):
        raise ValueError(f"Missing or stale two-prompt parity evidence for {method}")
    return receipt


@contextmanager
def eager_trace(target, events):
    # The diagnostic pass copies one argmax token per verifier row, outside all timed runs.
    def observed(module,args,kwargs,result):
        ids = kwargs["input_ids"] if "input_ids" in kwargs else args[0]
        logits = result.logits.detach()[0]
        if not events:
            events.append({"submitted":None,"accepted_before_stop":0,"tokens":[int(logits[-1].argmax())]})
        else:
            events.append(eager_decisions(ids[0].tolist(),logits.argmax(-1).tolist()))
    hook = target.register_forward_hook(observed,with_kwargs=True)
    try:
        yield
    finally:
        hook.remove()


class Eager:
    def __init__(self,key,arm,target_path,draft_path,src,eos):
        import torch
        from transformers import AutoModel, AutoModelForCausalLM
        self.eos = eos
        self.engine = self.draft = None
        if arm == "ar" or key == "dflash-author":
            self.target = AutoModelForCausalLM.from_pretrained(target_path, local_files_only=True,
                trust_remote_code=False, torch_dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda").eval()
            if arm == "draft":
                self.draft = AutoModel.from_pretrained(draft_path,local_files_only=True,trust_remote_code=True,
                    torch_dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda").eval()
                if self.draft.block_size != 16:
                    raise ValueError("Expected block-16 author checkpoints")
                self.draft.block_size = 8
        else:
            sys.path.insert(0,str(src))
            from deepspec.eval.eagle3 import Qwen3Eagle3Evaluator
            from deepspec.eval.dspark import Qwen3DSparkEvaluator
            cls = Qwen3Eagle3Evaluator if key == "eagle3" else Qwen3DSparkEvaluator
            opts = SimpleNamespace(tasks=[],temperature=0.,max_new_tokens=CAP,confidence_threshold=0.,
                      tensorboard_dir=None,step=None,target_name_or_path=target_path,draft_name_or_path=draft_path)
            self.engine = cls(0,opts)
            self.target = self.engine.target_model
            if self.engine.max_proposal_tokens != 7:
                raise ValueError("Expected a seven-proposal DeepSpec evaluator")

    def generate(self,prefix,audit):
        import torch
        tok = torch.tensor([prefix],device="cuda")
        events = []
        with torch.inference_mode(), eager_trace(self.target,events) if audit else nullcontext():
            if self.engine is not None:
                result = self.engine.generate_one_sample(input_ids=tok,stop_token_ids=self.eos)
                out = result.output_ids
                if audit and result.verify_count != len(events)-1:
                    raise ValueError("DeepSpec native verifier count differs from the trace")
            elif self.draft is not None:
                out = self.draft.spec_generate(self.target,tok,CAP,self.eos,0.)
            else:
                out = self.target.generate(input_ids=tok,attention_mask=torch.ones_like(tok),max_new_tokens=CAP,
                                  do_sample=False,eos_token_id=self.eos,pad_token_id=self.eos[0])
        values = out[0].tolist()
        if values[:len(prefix)] != prefix:
            raise ValueError("Producer changed prompt tokens")
        return values[len(prefix):], events

    def close(self):
        if self.engine is not None:
            self.engine.clean_up()


class Serving:
    def __init__(self,arm,target_path,draft_path,eos,trace,spec_method="eagle3",cap=CAP):
        from vllm import LLM, SamplingParams
        options = dict(model=target_path,tokenizer=target_path,dtype="bfloat16",tensor_parallel_size=1,
                       trust_remote_code=False,max_model_len=8192,max_num_seqs=1,enable_prefix_caching=False,
                       disable_log_stats=False,generation_config="vllm",load_format="safetensors",seed=42,
                       async_scheduling=False)
        if arm == "draft":
            options["speculative_config"] = dict(model=draft_path,method=spec_method,parallel_drafting=True,
                                                  num_speculative_tokens=7)
        self.trace = trace
        if trace is not None:
            os.environ["HPML_DEV_SCHEDULER_TRACE"] = str(trace)
            options["scheduler_cls"] = "training.released_peagle_scheduler.DevelopmentScheduler"
        self.llm = LLM(**options)
        self.sampling = SamplingParams(temperature=0.,max_tokens=cap,stop_token_ids=eos,detokenize=False)

    def generate(self,prefix,audit):
        start = self.trace.stat().st_size if self.trace and self.trace.exists() else 0
        rows = self.llm.generate([{"prompt_token_ids":prefix}], self.sampling,use_tqdm=False)
        if len(rows) != 1 or not rows[0].finished or rows[0].prompt_token_ids != prefix:
            raise ValueError("vLLM request failed to finish")
        events = []
        if audit:
            with self.trace.open("rb") as src:
                src.seek(start)
                events = [json.loads(s) for s in src]
            internal = {r["request_id"] for r in events}
            external = re.escape(rows[0].request_id)
            if len(internal) != 1 or not re.fullmatch(external + r"(?:-[a-fA-F0-9]{8})?", next(iter(internal))):
                raise ValueError("Missing, stale or mixed native request trace")
        return list(rows[0].outputs[0].token_ids), events

    def close(self):
        self.llm.llm_engine.engine_core.shutdown(timeout=60)


def cell(args):
    import torch
    from transformers import AutoTokenizer
    if torch.cuda.device_count() != 1 or "H100" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expose one allocated H100")
    if args.stage == "audit" and (args.arm != "draft" or args.repeat != 0):
        raise ValueError("Each diagnostic pass audits one drafter once")
    method,root = args.method,args.root.resolve()
    snap = json.loads((root/"teacher-snapshot.json").read_text())
    if snap["model_id"] != "Qwen/Qwen3-8B" or Path(snap["path"]).name != snap["revision"]:
        raise ValueError("Unexpected target")
    cat = load_catalog()
    rel = cat["models"][method]
    recorded = json.loads((root/"released-checkpoints"/(method+".json")).read_text())
    draft_path = Path(recorded["path"])
    if verify_release(method,draft_path,rel) != recorded:
        raise ValueError("Release checksum verification failed")
    prior = gate(args.gates,method,snap["revision"],rel["revision"])
    source = root/"sources"/rel["source"]
    if method in ("dspark","eagle3","dflash-deepspec"):
        checked_source(source,cat["sources"]["deepspec"])
    packages = {n:version(n) for n in (("torch","transformers","vllm","speculators") if method=="peagle"
                                        else ("torch","transformers"))}
    if packages != prior["identity"]["versions"]:
        raise ValueError("Execution environment differs from the parity qualification")
    if method == "peagle" and peagle_build(packages) != prior["identity"]["patched_build_sha256"]:
        raise ValueError("Patched serving build identity changed")
    tok = AutoTokenizer.from_pretrained(snap["path"],local_files_only=True,trust_remote_code=False)
    eos = json.loads((Path(snap["path"])/"generation_config.json").read_text())["eos_token_id"]
    eos = [eos] if isinstance(eos,int) else eos
    rows = read_panel()
    ids = [list(tok.apply_chat_template(r["messages"],tokenize=True,return_dict=False,enable_thinking=False,
                                        add_generation_prompt=True)) for r in rows]
    if any(len(p)+CAP > 8192 for p in ids):
        raise ValueError("Development prompt plus cap exceeds the common context window")
    folder = args.output.resolve()/f"{args.stage}-{args.repeat}-{method}-{args.arm}"
    folder.mkdir(parents=True,exist_ok=True)
    identity = {"target":snap["revision"],"model":rel["revision"],"method":method,"arm":args.arm,
                "stage":args.stage,"repeat":args.repeat,"panel_sha256":sha(PANEL),"cap":CAP,"eos":eos,
                "gate_sha256":sha(args.gates/method/"comparison.json"),"versions":packages,
                "source_sha256":{n:sha(HERE/n) for n in SOURCE_FILES},
                "backend":"patched vLLM V1 synchronous scheduler" if method=="peagle" else "Transformers eager SDPA",
                "gpu":torch.cuda.get_device_name(0),"cuda_runtime":torch.version.cuda,"node":socket.gethostname(),
                "warmup_prompt_ids":[rows[-2]["id"],rows[-1]["id"]],"seed":42}
    # CUDA device properties expose the UUID for the device visible to this process.
    identity["gpu_uuid"] = device_uuid()
    manifest = folder/"cell.json"
    if manifest.exists():
        old = json.loads(manifest.read_text())
        resumed = {**identity, "node":old["identity"]["node"], "gpu_uuid":old["identity"]["gpu_uuid"]}
        if old["identity"] != resumed or sha(folder/"rows.jsonl") != old["rows_sha256"]:
            raise ValueError("Completed cell identity changed")
        return
    # Every restart warms the fresh engine. Durable rows are reused only for the same recorded setup.
    progress = folder/"progress"
    if progress.exists():
        recorded = json.loads((progress/"identity.json").read_text())
        if recorded != identity:
            if {**recorded,"node":identity["node"],"gpu_uuid":identity["gpu_uuid"]} != identity:
                raise ValueError("Partially measured cell has different data, code or runtime")
            progress.rename(folder/f"earlier-device-{time.time_ns()}")
    if not progress.exists():
        with tempfile.TemporaryDirectory(dir=folder) as staging:
            temp = Path(staging)/"progress"
            temp.mkdir()
            write_record(temp/"identity.json", identity)
            temp.rename(progress)
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        tmp = Path(tmp)
        audit = args.stage == "audit"
        if method == "peagle":
            engine = Serving(args.arm,snap["path"],str(draft_path),eos,tmp/"scheduler.jsonl" if audit else None)
        else:
            engine = Eager(method,args.arm,snap["path"],str(draft_path),source,eos)
        try:
            for prefix in ids[-2:]:
                engine.generate(prefix,False)
            with (tmp/"rows.jsonl").open("w") as out:
                for index,(row,prefix) in enumerate(zip(rows,ids)):
                    partial = progress/f"{index:02}.json"
                    if partial.exists():
                        data = json.loads(partial.read_text())
                        if (data["id"],data["source"],data["prompt_ids"]) != (row["id"],row["source"],prefix):
                            raise ValueError("Saved partial row differs from the registered inputs")
                        print(json.dumps(data),file=out,flush=True)
                        continue
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    completion,events = engine.generate(prefix,audit)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter()-t0
                    if (not completion or len(completion)>CAP or any(t in eos for t in completion[:-1]) or
                            (len(completion)<CAP and completion[-1] not in eos)):
                        raise ValueError("Native completion violates the stop policy")
                    data = {"id":row["id"],"source":row["source"],"prompt_ids":prefix,"completion_ids":completion}
                    if audit:
                        data["accounting"] = account(events,completion,eos,CAP)
                    else:
                        data["request_seconds"] = elapsed
                    data["slurm_job_id"] = os.environ.get("SLURM_JOB_ID")
                    write_record(partial,data)
                    print(json.dumps(data),file=out,flush=True)
        finally:
            engine.close()
        (tmp/"rows.jsonl").replace(folder/"rows.jsonl")
        write_record(manifest,{"identity":identity,"rows_sha256":sha(folder/"rows.jsonl"),"count":len(rows),
                               "slurm_job_id":os.environ.get("SLURM_JOB_ID")})
        shutil.rmtree(progress)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("timed","audit","schedule","device-uuid"))
    p.add_argument("--method",choices=METHODS)
    p.add_argument("--arm",choices=("ar","draft"))
    p.add_argument("--repeat",type=int,choices=range(3),default=0)
    for name in ("root","gates","output"):
        p.add_argument("--"+name,type=Path)
    args=p.parse_args()
    if args.stage=="device-uuid":
        print(device_uuid())
        return
    if args.stage=="schedule":
        print(json.dumps(schedule(list(METHODS))))
        return
    if not all((args.method,args.arm,args.root,args.gates,args.output)):
        p.error("Measurement requires method, arm, root, gates and output")
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",VLLM_USE_V2_MODEL_RUNNER="0")
    cell(args)


if __name__=="__main__":
    main()
