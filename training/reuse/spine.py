"""DSpine feature writes and greedy refinement for a single 16-row block.

The CUDA path uses Tencent's published Triton kernels. A tensor reference makes
the predecessor indices, pre-write residual and precision testable on the CPU.
See Tencent/DSpine at the revision in peers.json, in particular
sglang_dspine/kernels/dspine.py and dspine_mlx/dspine_mlx/{bridge,propose}.py.
"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from .wide import prefix_maps


def write_reference(raw, anchor, read, book, packed_w, bias, write, eps=1e-6):
    """Return updated hidden states and the unmodified inputs to the final selector."""
    c = book.size(1)
    f = raw.float()
    rms = f.square().mean(-1).clamp_min(torch.finfo(torch.float32).tiny).sqrt()
    u = F.linear((f/(rms[:, None]+eps)).to(raw.dtype), read).float()
    code = math.sqrt(c)*u/(torch.linalg.vector_norm(u, dim=-1, keepdim=True)+eps)
    code[0] = math.sqrt(c)*book[anchor[0]].float()
    packed = F.linear(code.to(raw.dtype), packed_w)
    q, s, v = packed.float().chunk(3, dim=-1)
    message = torch.sigmoid(q[1:]+s[:-1]+bias.float()) * v[:-1]
    shifted = F.pad(message, (0, 0, 1, 0)).to(raw.dtype)
    delta = F.linear(shifted, write)
    result = (f+rms[:, None]*delta.float()).to(raw.dtype)
    return result, (raw, rms, packed)


def transition_scores(stash, norm, cand, ids, head, tg, tsv, bias):
    """Scores before RMS scaling for each position, predecessor and candidate."""
    raw, rms, packed = stash
    first = ids[:1, :1].expand(1, cand.size(1))
    prev = torch.cat([first, cand[:-1]], dim=0)
    s, v = tsv[prev].float().chunk(2, dim=-1)
    base = ((raw[1:].float()*norm.float())[:, None]*head[cand].float()).sum(-1)
    q = packed[1:, :s.size(-1)].float()
    messages = torch.sigmoid(q[:, None] + s + bias.float()) * v
    scores = messages @ tg[cand].float().transpose(-2, -1)
    return base[:, None] + rms[1:, None, None]*scores


def select_reference(stash, norm, cand, ids, head, tg, tsv, bias):
    """Select the maximum over the 16 allowed tokens for each possible predecessor."""
    values = transition_scores(stash, norm, cand, ids, head, tg, tsv, bias)
    indices = prefix_maps(values.argmax(-1)[None])
    return cand[None].gather(-1, indices).squeeze(-1)


class Bridge:
    def __init__(self, state, backbone, lm_head, kernels):
        self.w, self.kernels = state, kernels
        self.book = state["codebook"]
        self.bias = state["gate.bias"]
        self.write = state["feature_write_weights"]
        self.read = [*state["early_read_weights"].unbind(0), state["read_weight"]]
        if (len(self.read) != 5 or self.write.shape != (5, 4096, 512)
                or state["out.weight"].count_nonzero() or self.book.shape != (151936, 1024)
                or any(int(state[k]) != 1 for k in ("independent_write_version", "terminal_disabled_version"))):
            raise ValueError("Unsupported DSpine bridge")
        self.packed = torch.cat([state[name+".weight"] for name in ("gate", "predecessor_gate", "prev")])
        self.head, self.norm = lm_head.weight, backbone.norm.weight
        self.tg, self.tsv = kernels.build_serial_tables(
            self.head, self.norm, self.write[-1], self.packed[512:], self.book)

    def write_layer(self, x, ids, i):
        raw = x[0].contiguous()
        anchor = ids[:, 0].contiguous()
        if not x.is_cuda:
            z, stash = write_reference(raw, anchor, self.read[i], self.book,
                                        self.packed, self.bias, self.write[i])
            return z[None], stash
        # The common Transformers layer already added its residual. Its next
        # input RMSNorm will normalize the result, so omit the fused normalization.
        m, h = raw.shape
        k = self.kernels
        normed, saved = torch.empty_like(raw), torch.empty_like(raw)
        rms = raw.new_empty((m,), dtype=torch.float32)
        k.prepare_read[(m,)](raw, raw, saved, normed, rms, h, 1e-6, False, h, enable_fp_fusion=False)
        projected = F.linear(normed, self.read[i])
        code = torch.empty_like(projected)
        k.normalize_codes[(m,)](projected, self.book, anchor, code, 1024, m,
                                True, 1e-6, 1024, enable_fp_fusion=False)
        packed = F.linear(code, self.packed)
        msg = raw.new_empty((m, 512))
        k.feature_message[(m,)](packed, self.bias, msg, 512, m, 512, enable_fp_fusion=False)
        delta = F.linear(msg, self.write[i])
        valid = raw.new_ones((m,), dtype=torch.bool)
        out = torch.empty_like(raw)
        k.feature_finish[(m,)](saved, delta, rms, valid, self.norm, out, normed,
                               h, m, True, False, 1e-6, h, enable_fp_fusion=False)
        return out[None], (saved, rms, packed)

    def select(self, scores, stash, ids):
        if not scores.is_cuda:
            # Stable ordering makes tied CPU candidates reproducible. The GPU
            # kernel breaks ties inside its own set of selected 64-token chunks.
            cand = scores.argsort(dim=-1, descending=True, stable=True)[:, :16].sort(-1).values
        else:
            cand = self.kernels.topk_ids(scores, 16)
        return self.select_candidates(cand, stash, ids)

    def select_candidates(self, cand, stash, ids):
        if not cand.is_cuda:
            return select_reference(stash, self.norm, cand, ids, self.head, self.tg, self.tsv, self.bias)
        raw, rms, packed = stash
        k, n = self.kernels, ids.size(1)
        idx = k.serial_table(raw, self.norm, cand, ids, self.head, self.tg,
                             self.tsv, packed, rms, self.bias, n)
        out = ids.new_empty((1, n-1))
        k.serial_chain(idx, cand, out, n)
        return out
