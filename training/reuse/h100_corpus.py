"""Read the screened Qwen 4096-token corpus and reproduce seven-label windows."""
from __future__ import annotations

import hashlib
import json
from numbers import Integral
from pathlib import Path
import struct

import numpy as np
import torch

from ..corpus_sources import sha_file
from ..native_export_contract import TARGET
from .artifacts import digest
from .l40s_inputs import LEDGER
from .l40s_tokens import PARSER

CAP = 4096
ROWS = 1_197_236
VOCAB = 151_936
ANCHORS = 512
WIDTH = 7
MANIFEST_SHA256 = "dcf535bb79a3ed0568d36eb5c8a6148201c7f674ce3fa16108dff7a17561130d"


class Corpus:
    """Open the existing signed token stream read-only and bind runs to its manifest."""

    def __init__(self, folder):
        folder = Path(folder)
        raw_manifest = (folder / "manifest.json").read_bytes()
        if hashlib.sha256(raw_manifest).hexdigest() != MANIFEST_SHA256:
            raise ValueError("Changed l40s-20261213/inputs/manifest.json")
        inv = json.loads(raw_manifest)
        if (inv["target"] != TARGET or inv["parser"] != PARSER
                or inv["source"]["reference"] != LEDGER):
            raise ValueError("Unexpected Qwen target, parser or training split")
        for name in ("tokens.bin", "index-4096.npy", "counts.npy"):
            if sha_file(folder / name) != inv["files"][name]:
                raise ValueError(f"Training bytes changed in {name}")
        self.identity = digest(inv)
        index = np.load(folder / "index-4096.npy", allow_pickle=False)
        self._data = np.memmap(folder / "tokens.bin", dtype="<i4", mode="r")
        if index.dtype != np.int64 or index.shape != (ROWS, 5):
            raise ValueError("Unexpected 4096-token index shape or dtype")
        offsets, lengths, sources, replies, fallback = index.T
        if (np.any(offsets < 0) or np.any(lengths < 14) or np.any(lengths > CAP)
                or np.any(offsets > len(self._data) - lengths)
                or np.any(offsets[1:] < offsets[:-1] + lengths[:-1])
                or np.any(sources < 0) or np.unique(sources).size != ROWS
                or np.any(replies < 1) or np.any(replies > lengths)
                or np.any((fallback != 0) & (fallback != 1))):
            raise ValueError("Invalid token offsets, source IDs or reply counts")
        self.summary = dict(conversations=ROWS, replies=int(replies.sum()),
                            fallback_replies=int(replies @ fallback), tokens=int(lengths.sum()))
        if self.summary != inv["limits"][str(CAP)]:
            raise ValueError("The 4096-token index differs from the corpus inventory")
        index.setflags(write=False)
        self._index = index

    def __len__(self):
        return len(self._index)

    def row(self, index, device):
        """Decode -1-token_id for assistant positions, including token ID zero."""
        if not isinstance(index, Integral) or isinstance(index, bool) or not 0 <= index < len(self):
            raise IndexError("Invalid corpus row")
        offset, length, _, replies, _ = self._index[index]
        raw = self._data[offset:offset + length].astype(np.int64)
        assistant = raw < 0
        if (raw.min() < -VOCAB or raw.max() >= VOCAB or assistant.sum() < 14
                or not (assistant[:-1] & assistant[1:]).any()
                or int(assistant[0]) + (assistant[1:] & ~assistant[:-1]).sum() != replies):
            raise ValueError(f"Invalid token or assistant mask in row {index}")
        raw[assistant] = -1 - raw[assistant]
        ids = torch.from_numpy(raw).to(device)
        mask = torch.from_numpy(assistant).to(device=device, dtype=torch.long)
        return ids[None], mask[None]


def _integer(value):
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 0:
        raise ValueError("Expected a nonnegative integer")
    return int(value)


def order(n, epoch, seed=42):
    """Return the full permutation. The trainer drops only the last incomplete batch."""
    generator = torch.Generator(device="cpu").manual_seed(_integer(seed) + _integer(epoch))
    return torch.randperm(_integer(n), generator=generator, device="cpu").numpy()


def row_seed(n, epoch, offset, seed=42):
    """Use the position in the complete permutation, including the dropped tail."""
    n, offset = _integer(n), _integer(offset)
    if offset >= n:
        raise ValueError("Offset outside the epoch")
    return _integer(seed) + _integer(epoch) * n + offset


def _assistant(mask):
    if (mask.ndim != 2 or mask.size(0) != 1 or not 2 <= mask.size(1) <= CAP
            or mask.dtype != torch.long or not ((mask == 0) | (mask == 1)).all()):
        raise ValueError("Expected one binary assistant mask with at most 4096 tokens")
    return mask[0].bool()


def sample(mask, seed):
    """Mirror DeepSpec common.py's random ranks, omitting its masked padding slots."""
    generator = torch.Generator(device=mask.device).manual_seed(_integer(seed))
    active = _assistant(mask)
    valid = active[:-1] & active[1:]
    count = min(ANCHORS, int(valid.sum()))
    if not count:
        raise ValueError("Missing adjacent assistant tokens")
    scores = torch.rand(1, len(valid), device=mask.device, generator=generator)
    ranked = scores.masked_fill(~valid[None], 2.).sort(dim=1).indices
    return ranked[0, :count].sort().values


def windows(mask, starts):
    """Return absolute target offsets and validity through the first gap in each turn."""
    active = _assistant(mask)
    n = len(active)
    if (starts.ndim != 1 or starts.dtype != torch.long or starts.device != mask.device
            or not 1 <= len(starts) <= ANCHORS or starts.unique().numel() != len(starts)
            or not ((starts >= 0) & (starts < n - 1)).all()
            or not (active[starts] & active[starts + 1]).all()):
        raise ValueError("Require distinct anchors followed by another assistant token")
    offsets = starts[:, None] + torch.arange(1, WIDTH + 1, device=mask.device)
    positions = offsets.clamp_max(n - 1)
    valid = ((offsets < n) & active[positions]).long().cumprod(1).bool()
    return positions, valid


def receipt(ids, mask, starts):
    """Bind the input, mask, ordered anchors and exact scored targets to a stable hash."""
    if (ids.shape != mask.shape or ids.dtype != torch.long
            or ids.device != mask.device or starts.device != mask.device):
        raise ValueError("Expected aligned token IDs, mask and starts")
    ids, mask, starts = ids.cpu(), mask.cpu(), starts.cpu()
    positions, valid = windows(mask, starts)
    if not ((ids >= 0) & (ids < VOCAB)).all():
        raise ValueError("Invalid Qwen token ID")
    labels = ids[0, positions[valid]]
    counts = (ids.numel(), starts.numel(), labels.numel())
    h = hashlib.sha256(b"hpml-h100-4096-v1\0")
    h.update(struct.pack("<III", *counts))
    for field in (ids, mask, starts, valid, labels):
        h.update(field.numpy().astype("<i4", copy=False).tobytes())
    return dict(tokens=counts[0], anchors=counts[1], labels=counts[2], sha256=h.hexdigest())
