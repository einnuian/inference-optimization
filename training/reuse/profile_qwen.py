"""Trace one Qwen verification call at 1, 16 and 32 tokens with the PyTorch profiler.

Compare GPU kernel times across widths. The calls run without CUDA graphs so
that each kernel appears by name, which adds launch overhead to the call total.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

WIDTHS = (1, 16, 32)


@torch.inference_mode()
def trace(qwen, prompt, *, warmup=3):
    """Every call starts from the same committed prompt."""
    n, pos, cache = prompt.size(1), qwen.all_pos[None], qwen.make_cache()
    cuda = prompt.is_cuda

    def call(width):
        cache.crop(n)
        ids = prompt.new_zeros((1, width))
        qwen(ids, pos[:, n:n+width], cache, True, True)
        if cuda:
            torch.cuda.synchronize()

    qwen(prompt, pos[:, :n], cache, True, True, logits_to_keep=1)
    for width in WIDTHS:
        for _ in range(warmup):
            call(width)
    activities = [ProfilerActivity.CPU] + [ProfilerActivity.CUDA]*cuda
    with profile(activities=activities) as prof:
        for width in WIDTHS:
            with record_function(f"qwen_call_{width}_tokens"):
                call(width)
    return prof


def main():
    from .artifacts import panel, snapshot, target_model
    from .grouped_qwen import CacheQwen
    from .native_panel import LIMIT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="the HPML_TRAIN_ROOT directory")
    parser.add_argument("--out", type=Path, required=True, help="new directory for the trace")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    path = snapshot(args.root)
    torch.backends.cuda.matmul.allow_tf32 = False
    _, cases = panel(path, 30, 128, device="cuda")
    qwen = CacheQwen(target_model(path), capacity=LIMIT, fixed=True, ordered=True)
    qwen.uniform_norm = qwen.uniform_silu = True
    prof = trace(qwen, cases[0][1])
    table = prof.key_averages().table(sort_by="self_device_time_total", row_limit=20)
    print(torch.cuda.get_device_name(0), table, sep="\n")
    (args.out/"profile.txt").write_text(table+"\n")
    prof.export_chrome_trace(str(args.out/"trace.json"))


if __name__ == "__main__":
    main()
