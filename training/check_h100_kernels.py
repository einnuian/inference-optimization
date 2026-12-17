"""Exercise the exact native trainer imports and a compiled BF16 Triton kernel."""
from importlib.metadata import version
import json
import os
import sys

import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(a, b, out, n: tl.constexpr, block: tl.constexpr):
    ix = tl.program_id(0) * block + tl.arange(0, block)
    mask = ix < n
    tl.store(out + ix, tl.load(a + ix, mask=mask) + tl.load(b + ix, mask=mask), mask=mask)


def main():
    sys.path.insert(0, sys.argv[1])
    from deepspec.modeling.eagle3.loss import FusedLogSoftmaxLoss
    from deepspec.trainer import Qwen3DSparkTrainer, Qwen3Eagle3Trainer
    from speculators.models.peagle.core import PEagleDraftModel
    versions = {k:version(k).split("+")[0] for k in ("torch","transformers","triton","datasets")}
    if versions != {"torch":"2.9.1","transformers":"5.10.2","triton":"3.5.1","datasets":"4.8.5"}:
        raise RuntimeError(f"Package pin mismatch: {versions}")
    if "H100" not in torch.cuda.get_device_name(0) or not torch.cuda.is_bf16_supported() or torch.version.cuda != "12.6":
        raise RuntimeError("The native baseline environment requires the cu126 build and an allocated H100")
    a = torch.arange(4096, device="cuda", dtype=torch.float32).remainder(19).bfloat16()
    b = torch.full_like(a, 2.)
    out = torch.empty_like(a)
    add_kernel[(triton.cdiv(a.numel(), 256),)](a, b, out, n=a.numel(), block=256)
    torch.testing.assert_close(out, a+b, atol=0, rtol=0)
    m = torch.eye(64, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(m @ m, m, atol=0, rtol=0)
    # The fused Eagle3 soft-target CE exercises a native method-specific Triton kernel.
    logits = torch.tensor([[[1., -1., 0., 2.]]], device="cuda", requires_grad=True)
    target = torch.tensor([[[.25, .125, .5, .125]]], device="cuda")
    mask = torch.ones((1,1,1), device="cuda")
    val = FusedLogSoftmaxLoss.apply(logits, target, mask, 1.)
    expected = -(target * logits.log_softmax(-1)).sum()
    torch.testing.assert_close(val, expected)
    expected_grad = logits.detach().softmax(-1) - target
    val.backward()
    torch.testing.assert_close(logits.grad, expected_grad)
    torch.cuda.synchronize()
    print(json.dumps(dict(event="kernel_check", gpu=torch.cuda.get_device_name(0),
                          versions=versions, cuda=torch.version.cuda, slurm=os.getenv("SLURM_JOB_ID"),
                          imports=[t.__name__ for t in (Qwen3Eagle3Trainer,Qwen3DSparkTrainer,PEagleDraftModel)])))


if __name__ == "__main__":
    main()
