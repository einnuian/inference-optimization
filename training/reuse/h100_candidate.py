"""Verify a frozen H100 Compact milestone against its recorded training trajectory."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ..native_export_contract import TARGET
from . import h100_state as st
from .artifacts import GPUS, digest, read
from .compact import Compact
from .h100_train import CHECKS, audit

# These identifiers describe the pinned training release and the independently
# reconstructed training index, validation file and ordered 128 validation cuts.
RELEASE = "9140581fa6047a715b11d911949c2f0d66775e3c"
CORPUS = "a750cc89ac89209d468b7c6930bd838920df9c66eb8fe5d6981a7a4407e11e93"
VALIDATION = "e781d2aab93215e69464ecb58d1e66e8bbac371a292edd6d57415241d1b03782"
PANEL = "6bba2057a58d32e28530567ec1d01a72367b5b593afab56ae14b79ab8696b1e2"
DEEPSPEC = "005e03b81cec38b7da6399833d609ee89a2587f2"


def _signature(gpu):
    if gpu not in (GPUS["H100"], GPUS["H100-PCIe"]):
        raise ValueError("Expected H100 training")
    return dict(format=1, method="compact", corpus=CORPUS, validation=VALIDATION,
                seed=42, epochs=10, batch=512, steps=23380, cap=4096, anchors=512,
                width=7, warmup=935, peak=.0006, optimizer="AdamW .9/.999 eps=1e-8 wd=0 norm=1 fp32",
                sampler="cpu-ranks", release=RELEASE, target=TARGET, gpu=gpu, torch="2.9.1+cu126",
                cuda="12.6", transformers="5.10.2", deepspec=DEEPSPEC)


def _validate_result(m):
    one, n = m["first"]
    two, pairs = m["both"]
    matched, possible = m["matched"], m["possible"]
    counts = (one, n, two, pairs, matched, possible, m["distinct_blocks"], m["windows"], m["width"])
    if (any(type(x) is not int for x in counts) or n != 128 or m["windows"] != n or m["width"] != 7
            or not 0 <= two <= min(one, pairs) <= n or max(one, pairs) > n
            or not 1 <= m["distinct_blocks"] <= n or not n + pairs <= possible <= n + 6*pairs
            or not one + two <= matched <= min(one + 6*two, possible - (n-one) - (pairs-two))
            or m["mean"] != matched/n or m["panel_sha256"] != PANEL
            or m["inference_rule"] != "fresh seven-token greedy chain"
            or m["reference"] != "streamed greedy Qwen, capped at remaining response length or EOS"):
        raise ValueError("Invalid learning measurements or selection panel")


def _progress(folder, step):
    record = read(folder / "exposure.json")
    spec, progress = record["signature"], record["progress"]
    expected = _signature(spec["gpu"])
    if digest(spec) != digest(expected) or digest(progress) != record["progress_sha256"]:
        raise ValueError("Different training recipe or damaged exposure record")
    st.validate_progress(progress)
    if progress["step"] < step or str(step) not in progress["validations"]:
        raise ValueError("Training has not published this validated update")
    audit(progress)
    for n, (_, checksum) in CHECKS.items():
        if digest(progress["batches"][:n]) != checksum:
            raise ValueError("Different training examples or anchor positions")
    for metrics in progress["validations"].values():
        _validate_result(metrics)
    return expected, progress


def _weights(saved):
    with torch.device("meta"):
        template = Compact().bfloat16()
    layout = template.state_dict()
    if (set(saved) != {"header", "codes", "model"} or saved["codes"] is not None
            or list(saved["model"]) != list(layout)
            or len(layout) != 22 or sum(t.numel() for t in layout.values()) != 68_254_720):
        raise ValueError("Expected the original 22-tensor Compact")
    for k, weight in saved["model"].items():
        if (type(weight) is not torch.Tensor or weight.layout != torch.strided
                or weight.shape != layout[k].shape or weight.dtype != torch.bfloat16
                or not weight.is_contiguous() or not torch.isfinite(weight).all()):
            raise ValueError(f"Invalid Compact tensor {k}")
    template.load_state_dict(saved["model"], strict=True, assign=True)
    return template.eval().requires_grad_(False)


def load_candidate(folder, step, *, expected_sha=None):
    """Load one BF16 model on CPU. A later restart may already have advanced."""
    if type(step) is not int or step not in st.SAVES:
        raise ValueError("Choose a registered evaluation milestone")
    folder = Path(folder)
    stem = f"fixed-{step:05d}"
    spec, p = _progress(folder, step)
    info = read(folder / (stem + ".json"))
    if (info["name"] != stem + ".pt" or set(info) != {"name", "bytes", "sha256"}
            or type(info["bytes"]) is not int or not 0 < info["bytes"] < 145_000_000
            or expected_sha is not None and expected_sha != info["sha256"]):
        raise ValueError("Expected a pinned Compact inference checkpoint")
    if step == st.STEPS:
        complete = read(folder / "trained.json")
        if (complete["candidate"] != info or digest(complete["signature"]) != digest(spec)
                or digest(complete["progress"]) != digest(p)):
            raise ValueError("Final checkpoint disagrees with completion record")
    saved = st.load_verified(folder, info)
    header = dict(signature=spec, step=step, exposure=digest(p["batches"][:step]),
                  metrics=p["validations"][str(step)])
    if digest(saved["header"]) != digest(header):
        raise ValueError("Checkpoint and exposure disagree")
    return _weights(saved), dict(**header, **info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("step", type=int, choices=st.SAVES)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    model, evidence = load_candidate(args.folder, args.step, expected_sha=args.sha256)
    print(json.dumps(dict(**evidence, parameters=sum(t.numel() for t in model.parameters())),
                     indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
