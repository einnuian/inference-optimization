"""Count real assistant supervision separately from input length and window overlap."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def row_totals(stream, index, chunk=4096):
    """Count assistant positions and adjacent pairs without crossing conversations.

    A negative int32 represents one assistant token. For a run of L assistant
    tokens, the first label has L-1 possible anchors and the seventh has L-7
    (clipped at zero). The anchor sampler admits at most 512 pairs per row.
    """
    if not len(index) or chunk <= 0:
        raise ValueError("Empty index or invalid chunk size")
    offsets, lengths = index[:, :2].T
    ends = offsets + lengths
    if (np.any(offsets < 0) or np.any(lengths < 1) or np.any(ends > len(stream))
            or np.any(ends <= offsets) or np.any(offsets[1:] < ends[:-1])):
        raise ValueError("Conversation bounds overlap or exceed the stream")
    rows = np.empty((len(index), 4), dtype=np.int64)
    for start in range(0, len(index), chunk):
        batch = slice(start, start + chunk)
        origin = offsets[start]
        a = offsets[batch] - origin
        b = ends[batch] - origin
        valid = stream[origin:origin + b[-1]] < 0
        # Split at both row edges as skipped bytes may contain assistant tokens.
        cuts = np.union1d(np.flatnonzero(valid[1:] != valid[:-1]) + 1, np.r_[a, b])
        lo, hi = cuts[:-1], cuts[1:]
        owner = a.searchsorted(lo, side="right") - 1
        keep = valid[lo] & (hi <= b[owner])
        spans, owner = (hi - lo)[keep], owner[keep]
        counts = rows[batch]
        counts[:, 0] = np.bincount(owner, minlength=len(a))
        counts[:, 1] = np.bincount(owner, spans, len(a))
        counts[:, 2] = counts[:, 1] - counts[:, 0]
        pairs = spans - 1
        width = np.minimum(pairs, 7)
        slots = pairs * width - width * (width - 1) // 2
        counts[:, 3] = np.bincount(owner, slots, len(a))
    return rows


def account(index, rows):
    replies, assistant, pairs, labels = rows.T
    if not np.array_equal(replies, index[:, 3]) or np.any(pairs < 1):
        raise ValueError("Mismatch in assistant turns or eligible anchors")
    cap = np.minimum(pairs, 512)
    return dict(conversations=len(rows), replies=int(replies.sum()), input_tokens=int(index[:, 1].sum()),
                assistant_tokens=int(assistant.sum()), adjacent_pairs=int(pairs.sum()),
                sampled_starts=int(cap.sum()), capped_conversations=int((pairs > 512).sum()),
                expected_valid_labels=round(float((labels * cap / pairs).sum()), 2))


def represented(stream, index, counts, visits):
    """Measure exact duplicates and expected anchor coverage under sampling without replacement."""
    if len(index) != len(visits) or len(counts) != len(index) or np.any(visits < 0):
        raise ValueError("Misaligned row and presentation counts")
    first, repeats = {}, np.zeros(len(index), dtype=np.int64)
    for i, (offset, length) in enumerate(index[:, :2]):
        key = hashlib.sha256(stream[offset:offset + length]).digest()
        repeats[first.setdefault(key, i)] += visits[i]
    indices = np.flatnonzero(repeats)
    pairs = counts[indices, 2]
    if not len(indices) or np.any(pairs <= 0):
        raise ValueError("No eligible starts")
    # For any one of m pairs, a single visit misses it with probability 1 - min(512, m)/m.
    missed = np.maximum(0., 1. - 512. / pairs) ** repeats[indices]
    return dict(distinct_signed_sequences=len(indices), distinct_signed_tokens=int(index[indices, 1].sum()),
                distinct_assistant_tokens=int(counts[indices, 1].sum()), eligible_starts=int(pairs.sum()),
                max_presentations=int(repeats.max()),
                expected_distinct_starts=round(float(pairs @ (1. - missed)), 2))


def audit(folder):
    import torch

    folder = Path(folder)
    inv = json.loads((folder / "manifest.json").read_bytes())
    for name in ("tokens.bin", "index-3072.npy", "index-4096.npy", "index-8192.npy"):
        with (folder / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != inv["files"][name]:
                raise ValueError(f"File changed: {name}")
    data = np.memmap(folder / "tokens.bin", mode="r", dtype="<i4")
    result = {}
    for limit in (3072, 4096, 8192):
        index = np.load(folder / f"index-{limit}.npy", allow_pickle=False)
        counts = row_totals(data, index)
        summary = account(index, counts)
        ref = inv["limits"][str(limit)]
        if (summary["conversations"], summary["replies"], summary["input_tokens"]) != (
                ref["conversations"], ref["replies"], ref["tokens"]):
            raise ValueError("Index totals differ from the corpus manifest")
        result[str(limit)] = summary
        if limit == 4096:
            used = np.zeros(len(counts), dtype=np.int64)
            for epoch in range(10):
                perm = torch.randperm(len(index), generator=torch.Generator().manual_seed(42 + epoch))
                used[perm[:len(index) // 512 * 512].numpy()] += 1
            result["diversity"] = represented(data, index, counts, used)
            result["training"] = dict(
                conversations=int(used.sum()), distinct=int((used > 0).sum()),
                replies=int(used @ counts[:, 0]), input_tokens=int(used @ index[:, 1]),
                assistant_tokens=int(used @ counts[:, 1]),
                sampled_starts=int(used @ np.minimum(counts[:, 2], 512)))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(audit(parser.parse_args().folder), indent=2))
