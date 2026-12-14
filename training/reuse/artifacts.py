"""Shared checks and artifact loading for the Qwen3-8B exploratory experiments."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from uuid import UUID

import torch

from ..acquire_released import checked_source, load_catalog, verify_release
from ..candidate_retention import sha_file
from ..native_export_contract import TARGET, verify_export


GPUS = {"A6000": "NVIDIA RTX A6000", "L40": "NVIDIA L40", "L40S": "NVIDIA L40S",
        "H100": "NVIDIA H100 NVL", "H100-PCIe": "NVIDIA H100 PCIe"}
PANEL = Path(__file__).resolve().parents[1] / "released_dev32.json"
PANEL_SHA = "4afe1c6d3858ff4f7a69d7cc6a79d00b54f3c10a077dda3a5f83382ae9919c97"


def read(path):
    return json.loads(Path(path).read_text())


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def source(root):
    path = root / "sources/deepspec"
    checked_source(path, load_catalog()["sources"]["deepspec"])
    sys.path.insert(0, str(path))
    return path


def snapshot(root):
    receipt = read(root / "teacher-snapshot.json")
    path = Path(receipt["path"])
    if (receipt["model_id"] != "Qwen/Qwen3-8B" or receipt["revision"] != TARGET
            or path.name != TARGET):
        raise ValueError("Unexpected Qwen snapshot")
    shards = set(read(path / "model.safetensors.index.json")["weight_map"].values())
    frozen = receipt["verified_sha256"]
    required = shards | {"config.json", "model.safetensors.index.json",
                         "tokenizer.json", "tokenizer_config.json", "generation_config.json"}
    if not shards or not required.issubset(frozen):
        raise ValueError("Incomplete Qwen snapshot")
    for name, expected in frozen.items():
        if Path(name).name != name or sha_file(path / name) != expected:
            raise ValueError(f"Changed Qwen file {name}")
    return path


def resolve(root, key):
    if key.startswith("local-"):
        method = key.split("-")[1]
        run = root / "study-local-round1" / (method + "-s42")
        path = run / "export"
        meta = verify_export(path, run_dir=run, method=method)
        return path, meta["candidate_sha256"]
    ref = read(root / "released-checkpoints" / (key + ".json"))
    path = Path(ref["path"])
    verified = verify_release(key, path, load_catalog()["models"][key])
    if verified != ref:
        raise ValueError(f"Mismatched released weights for {key}")
    return path, ref["revision"]


def device_info(expected):
    import transformers
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Request one CUDA device")
    p = torch.cuda.get_device_properties(0)
    if p.name != GPUS[expected] or not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"Unexpected accelerator {p.name}")
    try:
        uid = UUID(str(getattr(p, "uuid", "")).removeprefix("GPU-"))
    except ValueError:
        uid = UUID(torch.cuda._raw_device_uuid_nvml()[torch.cuda._get_nvml_device_index(0)].removeprefix("GPU-"))
    if not uid.int:
        raise RuntimeError("Missing physical GPU id")
    return dict(gpu=p.name, uuid=str(uid), memory=p.total_memory, torch=str(torch.__version__),
                cuda=torch.version.cuda, transformers=transformers.__version__,
                host=platform.node(), slurm=os.environ.get("SLURM_JOB_ID"),
                release=os.environ.get("REUSE_COMMIT"), target=TARGET,
                deepspec=load_catalog()["sources"]["deepspec"]["revision"],
                driver=subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                                 "--format=csv,noheader"], text=True).splitlines()[0])


def target_model(path, device="cuda", **kwargs):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
        trust_remote_code=False, **kwargs).to(device).eval().requires_grad_(False)


def panel(path, count, cap, *, device="cuda"):
    from transformers import AutoTokenizer
    if sha_file(PANEL) != PANEL_SHA:
        raise ValueError("Development prompts have changed")
    rows = read(PANEL)["rows"]
    if len(rows) != 32 or count not in (10, 20, 30):
        raise ValueError("Use 1, 2 or 3 prompts from each development source")
    # Interleave the ten sources for informative partial runs.
    dev = [rows[3*i + j] for j in range(count//10) for i in range(10)]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    def encode(row):
        ids = list(tok.apply_chat_template(row["messages"], tokenize=True, return_dict=False,
                                           add_generation_prompt=True, enable_thinking=False))
        if len(ids) == 0 or len(ids) + cap + 16 > 8192:
            raise ValueError(f"Unexpected length for {row['id']}")
        return row["id"], torch.tensor([ids], dtype=torch.long, device=device)
    return list(map(encode, rows[-2:])), list(map(encode, dev))
