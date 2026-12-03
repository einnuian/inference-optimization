"""Run CPU import, configuration and miniature execution probes for two released drafters."""
import argparse
import copy
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys
from types import SimpleNamespace

from .acquire_released import load_catalog, verify_release, write_record
from .qualify_released import peagle_build


def author_dflash(snapshot):
    import torch
    from transformers import AutoConfig, AutoModel, Qwen3Config, Qwen3ForCausalLM
    if version("transformers") != "4.57.3":
        raise ValueError("The author DFlash loader requires Transformers 4.57.3 in this probe")
    cfg = AutoConfig.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    if cfg.auto_map["AutoModel"] != "dflash.DFlashDraftModel" or cfg.block_size != 16:
        raise ValueError("Unexpected released loader or native block size")
    # Keep the release's remote import path and shrink the tensors for a CPU correctness probe.
    cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size = 32, 64, 97
    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim = 4, 2, 8
    cfg.num_hidden_layers, cfg.num_target_layers = 2, 4
    cfg.layer_types = ["full_attention"] * 2
    cfg.dflash_config = {"target_layer_ids":[0, 2], "mask_token_id":96}
    cfg.bos_token_id, cfg.eos_token_id = 1, 2
    torch.manual_seed(42)
    torch.set_num_threads(1)
    draft = AutoModel.from_config(cfg, trust_remote_code=True, attn_implementation="sdpa", dtype=torch.float32).eval()
    target_cfg = Qwen3Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                             bos_token_id=1, eos_token_id=2, pad_token_id=0, max_position_embeddings=128)
    target_cfg._attn_implementation = "sdpa"
    target = Qwen3ForCausalLM(target_cfg).eval()
    draft.block_size = 8
    ids = torch.tensor([[1,5,21,14]])
    widths = []
    def observed(_, args, kwargs):
        widths.append(kwargs["noise_embedding"].shape[1] - 1)
    handle = draft.register_forward_pre_hook(observed, with_kwargs=True)
    try:
        with torch.inference_mode():
            output = draft.spec_generate(target, ids, 15, [], 0.)
            reference = ids
            for _ in range(15):
                nxt = target(reference, use_cache=False).logits[:,-1].argmax(-1)
                reference = torch.cat((reference,nxt[:,None]),dim=1)
        if not torch.equal(output,reference) or set(widths) != {7}:
            raise ValueError("Miniature DFlash seven-token execution or greedy parity failed")
    finally:
        handle.remove()
    return {"loader":type(draft).__name__, "scope":"miniature CPU model with random weights",
            "observed_widths":widths, "completion_ids":output[0,len(ids[0]):].tolist()}


def redhat_peagle(snapshot):
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm.model_executor.models.llama_eagle3 import Eagle3LlamaForCausalLM
    from vllm.transformers_utils.configs.speculators.base import SpeculatorsConfig
    from safetensors import safe_open
    versions = {name:version(name) for name in ("torch","transformers","vllm","speculators")}
    receipt = peagle_build(versions)
    cfg = json.loads((snapshot/"config.json").read_text())
    parsed = SpeculatorsConfig.extract_transformers_pre_trained_config(copy.deepcopy(cfg))
    opts = SpeculatorsConfig.extract_vllm_speculative_config(cfg)
    arch = "PeagleLlamaForCausalLM"
    if (parsed["architectures"] != [arch] or arch not in ModelRegistry.get_supported_archs()
            or parsed["eagle_aux_hidden_state_layer_ids"] != [2,18,33] or parsed["pard_token"] != 151669
            or parsed["num_hidden_layers"] != 4 or parsed["draft_vocab_size"] != 151936
            or opts != {"method":"eagle3","parallel_drafting":True,"num_speculative_tokens":7}):
        raise ValueError("Patched vLLM did not recognize the released four-layer, seven-position model")
    resolved, registered = ModelRegistry.resolve_model_cls(arch, SimpleNamespace(model_impl="vllm"))
    if resolved is not Eagle3LlamaForCausalLM or registered != arch:
        raise ValueError("P-EAGLE registry entry does not resolve to the expected vLLM loader")
    with safe_open(str(snapshot/"model.safetensors"),framework="pt",device="cpu") as weights:
        count = len(weights.keys())
    if count == 0:
        raise ValueError("Empty released weight inventory")
    return {"scope":"registered model, speculators config conversion, patched import and weight header",
            "loader":resolved.__module__ + "." + resolved.__name__, "architecture":registered, "settings":opts,
            "tensor_count":count, "patched_build_sha256":receipt}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", required=True, choices=["dflash-author","peagle"])
    p.add_argument("--root", required=True, type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    method = args.method
    output = root / "released-runtime-checks" / (method + ".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.unlink(missing_ok=True)
    snapshot_receipt = json.loads((root/"released-checkpoints"/(method+".json")).read_text())
    snapshot = Path(snapshot_receipt["path"])
    if verify_release(method,snapshot,load_catalog()["models"][method]) != snapshot_receipt:
        raise ValueError("Release verification receipt changed")
    checks = author_dflash(snapshot) if method == "dflash-author" else redhat_peagle(snapshot)
    names = ["torch","transformers","huggingface_hub","safetensors","tokenizers"]
    if method == "peagle":
        names += ["vllm","speculators"]
    record = {"status":"passed", "method":method, "model_revision":snapshot_receipt["revision"],
              "environment":sys.prefix, "python":platform.python_version(), "packages":{n:version(n) for n in names},
              "checks":checks, "scripts_sha256":{name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                          for name in ("check_released_runtime.py","acquire_released.py","qualify_released.py")},
              "slurm_job_id":os.environ.get("SLURM_JOB_ID")}
    write_record(output,record)
    print(json.dumps(record),flush=True)


if __name__ == "__main__":
    main()
