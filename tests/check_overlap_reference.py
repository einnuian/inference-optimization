"""Check the compact adaptation against the pinned, single-rank DeepSpec implementation."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch

from training.candidate_retention import sha_file
from training.reuse.artifacts import source
from training.reuse.overlap import (CE, CONFIDENCE, DECAY, L1, OverlapDraft, backward_turn, prepare_turn)

LOSS_SHA = "2e91efcaff780eec0748ef3f6f0a31374f119f609c664cc79289fdd922335328"


def reference(model, target, row, cuts, batch, device):
    from deepspec.modeling.dspark.common import DSparkForwardOutput
    from deepspec.modeling.dspark.loss import compute_dspark_loss
    mixed = device == "cuda" and next(model.parameters()).dtype != torch.bfloat16
    with torch.autocast(device, dtype=torch.bfloat16, enabled=mixed):
        x, z, h, actual, valid = prepare_turn(model, target, row, cuts)
        head = target.get_output_embeddings()
        outputs = DSparkForwardOutput(
            draft_logits=(head(x) + model.bias_out(z))[None],
            target_ids=actual[None], eval_mask=valid[None],
            block_keep_mask=valid.any(-1)[None],
            confidence_pred=model.confidence_logits(x, z).float()[None],
            aligned_target_logits=head(h)[None])
        # A single rank needs no communication. All loss computations run unchanged.
        with patch("torch.distributed.get_world_size", return_value=1):
            loss = compute_dspark_loss(outputs=outputs, loss_decay_gamma=4.0,
                                       ce_loss_alpha=.1, l1_loss_alpha=.9,
                                       confidence_head_alpha=1.)
    (loss / batch).backward()
    return loss.detach()


def run(root, device="cpu"):
    from test_compact import Frozen, TOY
    source(root)
    path = root / "sources/deepspec/deepspec/modeling/dspark/loss.py"
    if sha_file(path) != LOSS_SHA or (CE, L1, CONFIDENCE, DECAY) != (.1, .9, 1., 4.):
        raise ValueError("Unexpected reference or recipe")
    torch.manual_seed(42)
    base, target = OverlapDraft(TOY).to(device), Frozen().to(device)
    row = dict(prompt_ids=[3, 8], completion_ids=[4, 3, 7, 9, 4, 10, 1, 3, 11, 14, 5])
    atol, rtol = (1e-6, 1e-5) if device == "cpu" else (4e-4, .04)
    for cuts in ([0], [10], [0, 1, 3, 9, 10], [1, 2, 6, 8, 10]):
        ref = deepcopy(base)
        expected = reference(ref, target, row, cuts, 8, device)
        for size in (1, 3, 64):
            student = deepcopy(base)
            result = backward_turn(student, target, row, cuts, 8, chunk=size)
            torch.testing.assert_close(result[0], expected, atol=atol, rtol=rtol)
            gaps = []
            for key, p in student.named_parameters():
                g = ref.get_parameter(key).grad
                if g is None or p.grad is None:
                    raise RuntimeError(f"Missing gradient for {key}")
                torch.testing.assert_close(p.grad, g, atol=atol, rtol=rtol)
                gaps.append(float((p.grad - g).abs().max()))
            print("PARITY", device, cuts, size, len(gaps), float((expected-result[0]).abs()),
                  max(gaps), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(**vars(parser.parse_args()))
