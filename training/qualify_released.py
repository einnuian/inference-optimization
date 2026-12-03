"""Compare greedy IDs from a released seven-token drafter with its own AR backend on an H100."""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from .acquire_released import load_catalog, verify_release, checked_source, write_record


PROMPTS = ("Write the integers from one through twenty in ascending order.",
           "Write a Python function that returns the sum of the squares of a list of integers.")
CAP = 32


def mismatch(expected, observed):
    for i, (left, right) in enumerate(zip(expected, observed)):
        if left != right:
            return i
    return None if len(expected) == len(observed) else min(len(expected), len(observed))


def check_rows(ar, draft):
    if ar["stage"] != "ar" or draft["stage"] != "draft" or ar["identity"] != draft["identity"]:
        raise ValueError("Reference and draft qualification identities differ")
    if len(ar["outputs"]) != len(PROMPTS) or len(draft["outputs"]) != len(PROMPTS):
        raise ValueError("Qualification has missing prompt rows")
    for x, y in zip(ar["outputs"], draft["outputs"]):
        if x["prompt_ids"] != y["prompt_ids"] or not x["completion_ids"] or len(x["completion_ids"]) > CAP:
            raise ValueError("Incompatible prompt IDs or invalid reference completion")
        at = mismatch(x["completion_ids"], y["completion_ids"])
        if at is not None:
            raise ValueError(f"Greedy discrepancy at continuation position {at} for {x['prompt']!r}")
    if not draft["evidence"]["seven_observed"]:
        raise ValueError("The drafter did not expose evidence of a seven-proposal round")


def hf(ar, key, target_path, draft_path, source, ids, eos):
    import torch
    from transformers import AutoModel, AutoModelForCausalLM
    dev = torch.device("cuda", 0)
    engine = None
    evidence = {"seven_observed":False}
    if ar or key == "dflash-author":
        target = AutoModelForCausalLM.from_pretrained(target_path, torch_dtype=torch.bfloat16,
            local_files_only=True, trust_remote_code=False, attn_implementation="sdpa").to(dev).eval()
    if not ar:
        if key == "dflash-author":
            # The registered remote implementation and all of its local imports have verified blobs.
            model = AutoModel.from_pretrained(draft_path, torch_dtype=torch.bfloat16, local_files_only=True,
                                              trust_remote_code=True, attn_implementation="sdpa").to(dev).eval()
            if model.block_size != 16:
                raise ValueError("Unexpected native author checkpoint width")
            model.block_size = 8  # One anchor row and seven proposal rows.
            observed = []
            def record(module, args, kwargs):
                observed.append(kwargs["noise_embedding"].shape[1] - 1)
            hook = model.register_forward_pre_hook(record, with_kwargs=True)
        else:
            sys.path.insert(0, str(source))
            from deepspec.eval.eagle3 import Qwen3Eagle3Evaluator
            from deepspec.eval.dspark import Qwen3DSparkEvaluator
            opts = SimpleNamespace(tasks=[], temperature=0., max_new_tokens=CAP, confidence_threshold=0.,
                                   tensorboard_dir=None, step=None, target_name_or_path=target_path,
                                   draft_name_or_path=draft_path)
            cls = Qwen3Eagle3Evaluator if key == "eagle3" else Qwen3DSparkEvaluator
            engine = cls(0, opts)
            if engine.max_proposal_tokens != 7:
                raise ValueError("Unexpected DeepSpec proposal width")
            observed = []
    outputs = []
    try:
        with torch.inference_mode():
            for prompt in ids:
                tok = torch.tensor([prompt], device=dev)
                if ar:
                    out = target.generate(input_ids=tok, attention_mask=torch.ones_like(tok), max_new_tokens=CAP,
                                          do_sample=False, eos_token_id=eos, pad_token_id=eos[0])
                elif key == "dflash-author":
                    out = model.spec_generate(target, tok, CAP, eos, 0.)
                else:
                    result = engine.generate_one_sample(input_ids=tok, stop_token_ids=eos)
                    observed.extend(result.proposal_lengths)
                    out = result.output_ids
                returned = out[0].tolist()
                if returned[:len(prompt)] != prompt:
                    raise ValueError("Native producer changed the prompt IDs")
                outputs.append(returned[len(prompt):])
        if not ar:
            evidence.update(observed_widths=observed, seven_observed=bool(observed and max(observed) == 7))
    finally:
        if engine:
            engine.clean_up()
        if not ar and key == "dflash-author":
            hook.remove()
    return outputs, evidence


def peagle_build(versions):
    record_path = Path(sys.prefix) / "hpml-setup.json"
    raw = record_path.read_bytes()
    record = json.loads(raw)
    expected = {
        "source_revisions":{"VLLM":"752a3a504485790a2e8491cacbb35c137339ad34",
                            "SPECULATORS":"3251ed020cfc954717c1d075d83dca8721713f0c",
                            "HSPEC":"de911876905440bfd8edfa78b482050f7ac0279c"},
        "patch_sha256":{"VLLM":"2c59f719bcd1d5747971575f1e65f2770c05891487b353f38d72225f0ec52bdd",
                        "SPECULATORS":"8fd05dd3fbed949b47adc81aef9aeb1726011347015ffaaeecedc839fe472860"},
        "vllm_wheel_sha256":"9e206f370c934a2d4b6b1f05d3d09708d344e05d80260189ef19f60755709431",
        "patched_module_imports":"passed","cuda_runtime":"12.9",
    }
    if any(record.get(k) != v for k,v in expected.items()) or any(record.get(k) != v for k,v in versions.items()):
        raise ValueError("P-EAGLE runtime differs from the patched build record")
    if versions["vllm"] != "0.25.1+cu129.hspec" or versions["torch"] != "2.11.0+cu129":
        raise ValueError("Unexpected patched vLLM or CUDA Torch version")
    return hashlib.sha256(raw).hexdigest()


def peagle(ar, target_path, draft_path, ids, eos):
    from vllm import LLM, SamplingParams
    args = dict(model=target_path, tokenizer=target_path, dtype="bfloat16", tensor_parallel_size=1,
                trust_remote_code=False, max_model_len=8192, max_num_seqs=1, enable_prefix_caching=False,
                disable_log_stats=False, load_format="safetensors", generation_config="vllm", seed=42)
    if not ar:
        args["speculative_config"] = dict(model=draft_path, method="eagle3", parallel_drafting=True,
                                          num_speculative_tokens=7)
    llm = LLM(**args)
    opts = SamplingParams(temperature=0., max_tokens=CAP, stop_token_ids=eos)
    outputs = []
    for prefix in ids:
        results = llm.generate([{"prompt_token_ids":prefix}], opts, use_tqdm=False)
        if len(results) != 1 or results[0].prompt_token_ids != prefix or not results[0].finished:
            raise RuntimeError("vLLM failed to finish the expected prompt")
        outputs.append(list(results[0].outputs[0].token_ids))
    evidence = {"seven_observed": False}
    if not ar:
        counters = {}
        for metric in llm.get_metrics():
            if metric.name.startswith("vllm:spec_decode_") and hasattr(metric,"value"):
                counters[metric.name] = counters.get(metric.name, 0) + int(metric.value)
        rounds = counters.get("vllm:spec_decode_num_drafts", 0)
        proposals = counters.get("vllm:spec_decode_num_draft_tokens", 0)
        evidence.update(counters=counters, seven_observed=rounds > 0 and 6 * rounds < proposals <= 7 * rounds)
    return outputs, evidence


def main():
    cat = load_catalog()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("ar","draft","compare"))
    p.add_argument("--method", choices=list(cat["models"]), required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    key = args.method
    folder = args.output / key
    folder.mkdir(parents=True, exist_ok=True)
    passed = folder / "comparison.json"
    if args.stage == "compare":
        passed.unlink(missing_ok=True)
        records = [json.loads((folder/(s+".json")).read_text()) for s in ("ar","draft")]
        check_rows(*records)
        write_record(passed, {"status":"passed", "scope":"two greedy prompts at K=7", "identity":records[0]["identity"],
                              "rows_sha256": [hashlib.sha256((folder/(s+".json")).read_bytes()).hexdigest()
                                              for s in ("ar","draft")]})
        return
    for stale in (passed, folder/(args.stage+".json")):
        stale.unlink(missing_ok=True)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_USE_V2_MODEL_RUNNER="0")
    import torch
    from transformers import AutoTokenizer
    if torch.cuda.device_count() != 1 or "H100" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expose exactly one allocated H100 to each released-checkpoint probe")
    root = args.root.resolve()
    snap = json.loads((root / "teacher-snapshot.json").read_text())
    if snap["model_id"] != "Qwen/Qwen3-8B" or Path(snap["path"]).name != snap["revision"]:
        raise ValueError("The target must be the pinned Qwen3-8B")
    release = cat["models"][key]
    verified = json.loads((root/"released-checkpoints"/(key+".json")).read_text())
    draft_path = Path(verified["path"])
    if verify_release(key, draft_path, release) != verified:
        raise ValueError("Draft snapshot verification receipt differs")
    source = root / "sources" / release["source"]
    if key in {"eagle3","dflash-deepspec","dspark"}:
        checked_source(source, cat["sources"]["deepspec"])
    tokenizer = AutoTokenizer.from_pretrained(snap["path"], local_files_only=True, trust_remote_code=False)
    ids = [list(tokenizer.apply_chat_template([{"role":"user","content":v}], tokenize=True, return_dict=False,
                                               enable_thinking=False, add_generation_prompt=True)) for v in PROMPTS]
    eos = json.loads((Path(snap["path"])/"generation_config.json").read_text())["eos_token_id"]
    eos = [eos] if isinstance(eos,int) else eos
    versions = {n:version(n) for n in (("torch","transformers","vllm","speculators") if key == "peagle"
                                        else ("torch","transformers"))}
    ar = args.stage == "ar"
    build_receipt = None
    if key == "peagle":
        build_receipt = peagle_build(versions)
        outputs, evidence = peagle(ar, snap["path"], str(draft_path), ids, eos)
    else:
        expected = "4.57.3" if key == "dflash-author" else "5.10.2"
        if versions["transformers"] != expected:
            raise RuntimeError(f"Registered Transformers version is {expected} for {key}")
        outputs, evidence = hf(ar, key, snap["path"], str(draft_path), source, ids, eos)
    identity = {"method":key, "target_revision":snap["revision"], "draft_revision":release["revision"],
                "versions":versions, "patched_build_sha256":build_receipt, "cap":CAP, "eos":eos, "prompts":PROMPTS, "temperature":0.0,
                "catalog_sha256":verified["catalog_sha256"], "qualifier_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_record(folder/(args.stage+".json"), {"stage":args.stage,"identity":identity,"evidence":evidence,
                 "gpu":torch.cuda.get_device_name(0),"job_id":os.getenv("SLURM_JOB_ID"),
                 "outputs":[{"prompt":s,"prompt_ids":inp,"completion_ids":out} for s,inp,out in zip(PROMPTS,ids,outputs)]})


if __name__ == "__main__":
    main()
