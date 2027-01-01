"""Record the frozen training vocabulary for the fixed Golem draft projection."""
from pathlib import Path

import torch

from ..native_export_contract import TARGET
from . import narrow
from .train import BATCH, DATA_SHA, STEPS

WIDTH = 32768


def _receipt():
    return dict(manifest_sha256=DATA_SHA, target_revision=TARGET, split="train",
                field="completion_ids", turns=STEPS*BATCH, tokens=14498356,
                distinct=67214, ranking="frequency_desc_id_asc",
                order_sha256=narrow.ORDER_SHA, width=WIDTH)


def load_order(root):
    """Check both splits for integrity. Only training completions contribute counts."""
    order = narrow.training_ids(Path(root))
    if order.device.type != "cpu" or order.dtype != torch.long:
        raise ValueError("Expected a CPU training order of integer token IDs")
    return order, _receipt()


def verify_order(receipt):
    """Check the recorded source and projection rule without reopening the corpus."""
    expected = _receipt()
    if (not isinstance(receipt, dict) or receipt.keys() != expected.keys()
            or any(type(receipt[k]) is not type(v) or receipt[k] != v for k, v in expected.items())):
        raise ValueError("The fixed draft vocabulary requires the frozen training order")
