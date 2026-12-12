"""Transfer the published DSpark update rule to our two-layer drafter."""

from __future__ import annotations

import inspect
from pathlib import Path
import sys

import torch

from ..candidate_retention import sha_file
from .artifacts import digest
from .selection import FEATURES

OPT = "ea75383106d5aba2412461fa800e1aa2ec19199499e31d5b9204744bf05cce3e"
RECIPE = "d784afd88119f4228177be71e45a5e80c069a0eec7ab6077f89c99aff444ec84"
SAMPLER = "45273cf6c806cdb1ad249df3e3b4d4dd34be47e74ae342608f60ede39febd088"
TURNS = 18618
SEED = 42
BATCH = 512
EPOCHS = 10
PER_PASS = TURNS // BATCH
STEPS = EPOCHS * PER_PASS
# Four updates consume as many turns as the early CPU controls.
MILESTONES = (0, 4, 14, *range(PER_PASS, STEPS + 1, PER_PASS))
KEEP = (4, PER_PASS, 2 * PER_PASS)


def validate(args):
    if (
        args.gpu not in ("A6000", "L40", "L40S")
        or not args.features
        or args.limit != STEPS
        or args.mode != "overlap"
        or args.anchors != 512
        or args.chunk != 64
        or args.sampler != "assistant"
        or args.turns_per_update != BATCH
        or getattr(args, "capacity", None) is not None
        or getattr(args, "revisit", None) is not None
        or args.pause_after not in (None, *KEEP)
    ):
        raise ValueError(
            "The DeepSpec transfer requires the ten-pass GPU recipe and assistant-only anchors"
        )


def order():
    """Use the same single-rank permutation and incomplete-batch rule as train_native."""
    indices = []
    for epoch in range(EPOCHS):
        gen = torch.Generator().manual_seed(SEED + epoch)
        indices.extend(torch.randperm(TURNS, generator=gen)[: PER_PASS * BATCH].tolist())
    return indices


def signature():
    return dict(
        steps=STEPS,
        limit=STEPS,
        batch=BATCH,
        anchors=512,
        sampler="assistant",
        chunk=64,
        update_by="deepspec",
        order=digest(order()),
        mode="overlap",
        selection=FEATURES,
        seed=SEED,
        gpu="A6000|l40|l40s",
        transfer=dict(
            optimizer=OPT,
            sampler=SAMPLER,
            config=RECIPE,
            lr=0.0006,
            warmup_ratio=0.04,
            decay=0.0,
            passes=EPOCHS,
            precision="bf16",
            examples="local_turns",
            max_length=None,
        ),
    )


def verify(spec, step):
    if (
        any(spec.get(k) != v for k, v in signature().items())
        or step not in MILESTONES
        or {"capacity", "revisit", "intervention"} & spec.keys()
    ):
        raise ValueError("Incompatible compact transfer or checkpoint")


def components(repo):
    """Check both the upstream files and their resolved import locations."""
    repo = Path(repo).resolve()
    common = repo / "deepspec/modeling/dspark/common.py"
    optim = repo / "deepspec/utils/optim.py"
    cfg = repo / "config/dspark/dspark_qwen3_8b.py"
    if (sha_file(common), sha_file(optim), sha_file(cfg)) != (SAMPLER, OPT, RECIPE):
        raise ValueError("Use the original DeepSpec Qwen3-8B recipe at 005e03b")
    sys.path.insert(0, str(repo))
    try:
        from deepspec.modeling.dspark.common import sample_anchor_positions
        from deepspec.utils import BF16Optimizer
    finally:
        sys.path.pop(0)
    for item, path in ((sample_anchor_positions, common), (BF16Optimizer, optim)):
        if Path(inspect.getfile(item)).resolve() != path:
            raise ValueError("Another DeepSpec checkout is active")
    return sample_anchor_positions, BF16Optimizer


def optimizer(factory, model):
    if any(p.dtype != torch.bfloat16 for p in model.parameters()):
        raise ValueError("Use BF16 model weights and the reference FP32 optimizer")
    return factory(model, lr=0.0006, total_steps=STEPS, warmup_ratio=0.04, weight_decay=0.0)


def sample(sampler, row, cursor, device):
    """Convert the author's preceding-token indices to Compact's first label indices."""
    if not 0 <= cursor < STEPS * BATCH:
        raise ValueError("Unexpected turn in reference schedule")
    prefix, answer = len(row["prompt_ids"]), len(row["completion_ids"])
    # The split reader has verified the entire assistant mask against the token sequences.
    if prefix < 1 or answer < 2:
        raise ValueError("Need at least one pair of adjacent assistant tokens")
    epoch, offset = divmod(cursor, PER_PASS * BATCH)
    torch.manual_seed(SEED + epoch * TURNS + offset)
    mask = torch.tensor([row["assistant_loss_mask"]], device=device)
    anchors, keep = sampler(seq_len=prefix + answer, loss_mask=mask, num_anchors=512, device=device)
    indices = (anchors[0, keep[0]] + 1 - prefix).tolist()
    if (
        len(indices) != min(answer - 1, 512)
        or len(set(indices)) != len(indices)
        or min(indices) < 1
        or max(indices) >= answer
    ):
        raise ValueError("Invalid sampled positions in assistant response")
    return indices
