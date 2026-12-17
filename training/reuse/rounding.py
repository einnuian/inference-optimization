"""Diagnose a single replay difference while keeping the measured predictions fixed."""
from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .compact import Compact


def platform():
    path = Path("/proc/cpuinfo")
    info = path.read_text().splitlines() if path.is_file() else []
    model = next((s.partition(":")[2].strip() for s in info if s.startswith("model name")), None)
    return dict(cpu=model, threads=torch.get_num_threads(),
                capability=torch.backends.cpu.get_cpu_capability(),
                mkldnn=torch.backends.mkldnn.enabled, torch=str(torch.__version__))


def signature(x):
    return hashlib.sha256(x.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def margin(scores, label):
    """Compare the label with the strongest competing token and preserve argmax ties."""
    if (scores.ndim != 1 or len(scores) < 2 or not 0 <= label < len(scores)
            or not torch.isfinite(scores).all()):
        raise ValueError("Invalid scores or target token")
    other = scores.clone()
    other[label] = -torch.inf
    competitor = other.argmax().item()
    return dict(gap=scores[label].item()-scores[competitor].item(),
                match=bool(scores.argmax().item() == label),
                ties=int((scores == scores.max()).sum()), scores_sha256=signature(scores))


def trace(model, target, frame):
    """Rescore one frozen block, entering the true predecessor only after drafting."""
    if type(model) is not Compact or model.training or model.features.weight.device.type != "cpu":
        raise ValueError("Use an unmodified Compact checkpoint in CPU evaluation mode")
    dtype = model.features.weight.dtype
    embed, head = target.get_input_embeddings(), target.get_output_embeddings()
    if head.bias is not None or head.weight.shape != (model.c.vocab, model.c.target):
        raise ValueError("Expected the frozen Qwen readout")
    memory = model.memory([x.to(dtype) for x in frame["memory"]])
    anchor = frame["previous"][:1]
    states = model(memory, anchor.new_tensor([len(memory)]), embed(anchor).to(dtype))
    base = F.linear(states, head.weight.to(dtype))
    gold = frame["greedy"]
    if not 0 < len(gold) <= model.c.slots:
        raise ValueError("Expected a nonempty prefix of the draft")
    entries = []
    previous = anchor
    for j, token in enumerate(gold):
        update = model.correction(embed(previous).to(dtype))
        entry = margin((base[:, j]+update)[0], token)
        entry.update(bias_sha256=signature(update), base_sha256=signature(base[:, j]))
        entries.append(entry)
        previous = anchor.new_tensor([token])
    hits = next((j for j, row in enumerate(entries) if not row["match"]), len(gold))
    return dict(hits=hits, memory_sha256=signature(memory), states_sha256=signature(states),
                slots=entries)


@torch.inference_mode()
def probe(model, target, frame, hits):
    if model.features.weight.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 evaluation weights")
    normal = trace(model, target, frame)
    if normal["hits"] != hits:
        raise ValueError("Instrumented replay changed the measured prefix")
    with sdpa_kernel(SDPBackend.MATH):
        math = trace(model, target, frame)
    with torch.backends.mkldnn.flags(enabled=False):
        plain = trace(model, target, frame)
    # Convert the same BF16 values, including model weights. This tests arithmetic
    # precision, independently of any information lost by casting the checkpoint.
    higher = trace(deepcopy(model).float(), target, frame)
    return dict(original=normal, math_attention=math, without_mkldnn=plain,
                fp32_from_bf16=higher)
