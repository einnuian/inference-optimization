"""Speculative rejection for the categorical laws represented by finite FP32 weights.

Comparisons use the FP64 uniform actually drawn. Ambiguous decisions are resolved against
integer multiples of 2**-149, the FP32 subnormal unit. Residual draws use inverse CDF with the
same uniform in both fast and fallback paths. This is finite machine sampling: softmax can
underflow, torch.multinomial draws the proposal/bonus, and FP64 uniforms have a finite grid.
"""
from __future__ import annotations

import torch

from .reserve_rollout import Outcome, _integer_masses, verify as training_verify


def _sums_and_guard(p, q):
    # For n nonnegative FP32 inputs, FP64 summation relative error is bounded by
    # gamma_(n-1) = (n-1)*u/(1-(n-1)*u), irrespective of the reduction tree.
    # The margin also covers product rounding, subtraction, and the CDF reduction.
    n = p.shape[-1]
    guard = 16 * (n + 4) * 2.0**-52
    if n < 1 or guard >= .01:
        raise ValueError("Unsupported categorical vocabulary size")
    zp, zq = p.sum(-1, dtype=torch.float64), q.sum(-1, dtype=torch.float64)
    torch._assert_async((torch.isfinite(zp) & (zp > 0)).all(), "Invalid target categorical distribution")
    torch._assert_async((torch.isfinite(zq) & (zq > 0)).all(), "Invalid proposal categorical distribution")
    return zp, zq, guard


def _exact_rows(p, q):
    pm = _integer_masses(p)
    qm = _integer_masses(q)
    return pm, qm, sum(pm), sum(qm)


def _exact_accept(masses, token, u):
    pm, qm, zp, zq = masses
    numerator, denominator = float(u).as_integer_ratio()
    return numerator * qm[token] * zp < denominator * pm[token] * zq


def _exact_residual(masses, u):
    pm, qm, zp, zq = masses
    surplus = [max(0, a*zq - b*zp) for a, b in zip(pm, qm)]
    numerator, denominator = float(u).as_integer_ratio()
    threshold = numerator * sum(surplus)
    prefix = 0
    for token, value in enumerate(surplus):
        prefix += value
        if prefix * denominator > threshold:
            return token
    raise ValueError("A rejected proposal requires positive exact residual mass")


def _draw_residual(p, q, zp, zq, guard, generator, masses):
    u = torch.rand((), device=p.device, dtype=torch.float64, generator=generator)
    # Positive cross-products are proportional to the normalized residual. Catastrophic
    # cancellation can hide true mass even when another positive FP64 entry survives.
    surplus = (p.double() * zq - q.double() * zp).clamp_min_(0)
    cdf = surplus.cumsum(0)
    total = cdf[-1]
    threshold = u * total
    k = torch.searchsorted(cdf, threshold, right=True).clamp_max(p.numel()-1)
    previous = cdf.gather(0, (k - 1).clamp_min(0).view(1))[0]
    current = cdf.gather(0, k.view(1))[0]
    # max(0, x) is 1-Lipschitz. Summing the absolute cross-product errors
    # costs O(gamma_n * 2*Zp*Zq), for any CDF prefix. The envelope covers
    # both prefix and u*total error and the rounding of their comparison.
    band = guard * (4 * zp * zq + 4 * total)
    certified = ((k == 0) | (threshold - previous > band)) & (current - threshold > band)
    token = int(torch.where(certified, k, -1).item())
    if token < 0:
        token = _exact_residual(masses if masses is not None else _exact_rows(p, q), u)
    return torch.tensor([token], device=p.device, dtype=torch.long)


def verify_weights(p, q, ids, stops, *, remaining=None, generator=None):
    """Verify [width+1,vocab] target and [width,vocab] proposal FP32 softmax weights.

    Return the accepted count, whether the final token is an accepted EOS/cap token, the
    last token, and the emitted prefix. Inputs to this internal kernel come from softmax.
    """
    width = ids.numel()
    remaining = width + 1 if remaining is None else remaining
    if (not 1 <= width <= remaining or p.ndim != 2 or q.ndim != 2 or p.dtype != torch.float32
            or q.dtype != torch.float32 or p.shape != (width + 1, q.shape[1]) or q.shape[0] != width):
        raise ValueError("Inconsistent FP32 target and proposal weights")
    zp, zq, guard = _sums_and_guard(p, q)
    py = p[:-1].gather(1, ids[:, None]).squeeze(1).double()
    qy = q.gather(1, ids[:, None]).squeeze(1).double()
    torch._assert_async((qy > 0).all(), "Submitted token has zero proposal weight")
    uniform = torch.rand(width, device=p.device, dtype=torch.float64, generator=generator)
    right = py * zq
    left = (uniform * qy) * zp[:-1]
    accepted = left < right
    ambiguous = ((right - left).abs() <= guard * (left + right)) & (py > 0)
    positions = torch.arange(width, device=p.device)
    is_stop = torch.isin(ids, stops)
    masses = None
    while True:
        # Locate the first reached exceptional comparison, rejection, or accepted EOS.
        # All three decisions share one host transfer on the common path.
        flags = torch.where(ambiguous, 3*positions + 2, torch.where(
            ~accepted, 3*positions, torch.where(is_stop, 3*positions + 1, 3*width)))
        decision = int(flags.min().item())
        j, kind = divmod(decision, 3)
        if j == width:
            if width == remaining:
                return width, True, ids[-1:], ids
            bonus = torch.multinomial(p[-1], 1, generator=generator)
            return width, False, bonus, torch.cat((ids, bonus))
        if kind == 2:
            masses = _exact_rows(p[j], q[j])
            if _exact_accept(masses, int(ids[j]), uniform[j]):
                accepted[j] = True
                ambiguous[j] = False
                masses = None
                continue
            kind = 0
        if kind == 1:
            return j + 1, True, ids[j:j + 1], ids[:j + 1]
        correction = _draw_residual(p[j], q[j], zp[j], zq[j], guard, generator, masses)
        return j, False, correction, torch.cat((ids[:j], correction))


def verify_logits(proposals, q_logits, p_logits, mode, eos, remaining, generator):
    """Use the training verifier's interface for complete-response inference only."""
    if mode == "greedy":
        return training_verify(proposals, q_logits, p_logits, mode, eos, remaining, generator)
    if mode != "stochastic" or proposals.ndim != 1:
        raise ValueError("Unknown verifier mode or invalid proposal dimensions")
    # ReserveB draws each proposal through a one-dimensional softmax. Reproduce
    # that same operation and layout for the corresponding conditional weights.
    q = torch.stack([row.float().softmax(-1) for row in q_logits])
    p = p_logits.float().softmax(-1)
    stops = torch.as_tensor(tuple(eos), device=proposals.device, dtype=torch.long)
    n, ended_on_accepted, _, emitted = verify_weights(p, q, proposals, stops, remaining=remaining, generator=generator)
    output = emitted.tolist()
    rejected = n < len(proposals) and not ended_on_accepted
    return Outcome(output, n, n + int(rejected), rejected, output[-1] in eos or len(output) == remaining)
