"""Qualify D-PACE author losses and PaPaSpec Appendix D conditioning on CPU."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from .acquire_released import checked_source, load_catalog, write_record

PAPER = "https://arxiv.org/html/2611.37439v1#A4.SS2"


def mix_rows(projected, prefix, arrived, alpha, beta):
    """Mix preprojected target rows with distinct weights in the verified prefix and active block."""
    import torch
    from torch.nn.functional import rms_norm
    if projected.ndim != 3:
        raise ValueError("Use a tensor indexed by position, target tap, and feature")
    rows, taps, width = projected.shape
    if not (0 <= prefix <= rows and 1 <= arrived <= taps and alpha.shape == beta.shape == (taps,)):
        raise ValueError("Invalid prefix length, available depth, or mixing logits")
    # Slicing before contraction also supports uncomputed target taps represented by NaN.
    committed = (projected[:prefix] * alpha.softmax(0)[None,:,None]).sum(1)
    current = (projected[prefix:,:arrived] * beta[:arrived].softmax(0)[None,:,None]).sum(1)
    return rms_norm(torch.cat((committed, current)), (width,), eps=1e-6)


def check_conditioning():
    import torch
    rng = torch.Generator().manual_seed(42)
    cases = 0
    for prefix_len in (0, 1, 4):
        for arrived in range(1,6):
            for active_len in (0,1,7):
                x = torch.randn(prefix_len + active_len,5,8, generator=rng, dtype=torch.float64,
                                requires_grad=True)
                a, b = torch.randn(2,5, generator=rng, dtype=x.dtype).requires_grad_().unbind()
                y = mix_rows(x, prefix_len, arrived, a, b)
                changed = x.detach().clone()
                changed[prefix_len:,arrived:] = torch.nan
                torch.testing.assert_close(mix_rows(changed,prefix_len,arrived,a,b), y)
                # Independently sum allowed projected vectors in Python order.
                for pos in range(len(x)):
                    logits = a if pos < prefix_len else b[:arrived]
                    coeff = (logits-logits.max()).exp()
                    u = sum((w / coeff.sum()) * x[pos,j] for j,w in enumerate(coeff))
                    ref = u * (u.square().mean()+1e-6).rsqrt()
                    torch.testing.assert_close(y[pos],ref)
                if active_len:
                    g, bg = torch.autograd.grad(y[prefix_len:,0].sum(), (x,b))
                    if g[:prefix_len].count_nonzero() or g[prefix_len:,arrived:].count_nonzero() or bg[arrived:].count_nonzero():
                        raise AssertionError("An active block row depends on an unavailable target latent or mixing weight")
                cases += 1
    return {"scope":"Appendix D.2 mixing values and unavailable-depth gradients", "cases":cases,"source":PAPER}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.unlink(missing_ok=True)
    source = load_catalog()["sources"]["dpace"]
    checkout = args.root.resolve() / "sources" / "dpace"
    checked_source(checkout, source)
    tests = checkout / "tests" / "test_utils"
    env = {**os.environ, "PYTHONPATH":str(checkout), "PYTHONDONTWRITEBYTECODE":"1"}
    subprocess.run([sys.executable,"-m","unittest","discover","-s",str(tests),
                    "-p","test_dflash_losses.py","-v"], cwd=checkout, env=env, check=True)
    record = {"status":"passed", "qualifier_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "dpace":{"revision":source["revision"], "suite":"tests/test_utils/test_dflash_losses.py"},
              "papaspec":check_conditioning()}
    write_record(args.output,record)
    print(json.dumps(record))


if __name__ == "__main__":
    main()
