"""Measure native DeepSpec requests with the project's full-distribution stochastic verifier."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
import math
from unittest.mock import patch

import torch

from .reserve_rollout import _exact_correction


def visible_round_counts(submitted, accepted, emitted, output_length):
    """The prefill contributes one token. The last verification can extend past the cap."""
    if not (len(submitted) == len(accepted) == len(emitted)) or output_length < 1:
        raise ValueError("Inconsistent native verification counts")
    remaining = output_length - 1
    kept_accepts = 0
    for width, n_accepted, n_emitted in zip(submitted, accepted, emitted):
        if not 0 <= n_accepted <= width <= 7 or n_emitted not in (n_accepted, n_accepted + 1):
            raise ValueError("Native proposal accounting is inconsistent")
        kept = min(remaining, n_emitted)
        kept_accepts += min(kept, n_accepted)
        remaining -= kept
    if remaining:
        raise ValueError("Native verification rounds do not cover the visible response")
    return dict(proposed_tokens=sum(submitted), accepted_tokens=kept_accepts,
                accepted_before_cap=sum(accepted), verification_rounds=len(submitted))


class MatchedDraws:
    """Use one categorical draw per native proposal batch and retain its exact FP32 weights."""

    def __init__(self, temperature):
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Expected a positive finite stochastic temperature")
        self.temperature = temperature
        self.weights = []

    def sample(self, logits, temperature):
        if temperature != self.temperature or logits.ndim != 3 or logits.size(0) != 1:
            raise ValueError("Unexpected proposal sampling temperature or batch")
        weights = (logits.float() / temperature).softmax(-1)
        tokens = torch.multinomial(weights[0], 1).view(1, -1)
        self.weights.append(weights)
        return tokens

    def probabilities(self, logits, temperature):
        # EAGLE and the Markov head call sample() once per sequential position.
        # Parallel DFlash already supplies all slots in one tensor.
        if not self.weights or temperature != self.temperature:
            raise ValueError("The stochastic proposal bypassed the registered draw")
        weights = self.weights[0] if len(self.weights) == 1 else torch.cat(self.weights, dim=1)
        self.weights.clear()
        if weights.shape != logits.shape:
            raise ValueError("Native proposal and sampled distribution shapes differ")
        return weights


def batch_verify(p, q, ids, stops):
    """Verify a complete native proposal in parallel and return the emitted prefix and correction."""
    width = ids.numel()
    if p.shape != (width + 1, q.shape[-1]) or q.shape != (width, p.shape[-1]) or width < 1:
        raise ValueError("Inconsistent target and proposal distribution shapes")
    # Multinomial draws relative weights. Their FP32 entries can sum to slightly different totals.
    zp, zq = p.sum(dim=-1, dtype=torch.float64), q.sum(dim=-1, dtype=torch.float64)
    torch._assert_async(torch.isfinite(zp).all() & (zp > 0).all(), "Invalid target categorical distribution")
    py = p[:-1].gather(1, ids[:, None]).squeeze(1).double() / zp[:-1]
    qy = q.gather(1, ids[:, None]).squeeze(1).double() / zq
    # Every submitted token was drawn from its very own q row, so q(y) is positive.
    uniform = torch.rand(width, device=p.device, dtype=torch.float64)
    accepted = uniform < (py / qy).clamp_max(1)
    positions = torch.arange(width, device=p.device)
    is_stop = torch.isin(ids, stops)
    while True:
        # One host decision per round, like the native prefix-length extraction.
        # Codes 2*j and 2*j+1 denote the first rejection or the first accepted EOS.
        boundaries = torch.where(~accepted, 2 * positions,
                                 torch.where(is_stop, 2 * positions + 1, 2 * width))
        first = int(boundaries.min().item())
        j = first // 2
        if j == width:
            bonus = torch.multinomial(p[-1], 1)
            return width, False, bonus, torch.cat((ids, bonus))
        if first % 2:
            return j + 1, True, ids[j:j + 1], ids[:j + 1]
        residual = (p[j].double() / zp[j] - q[j].double() / zq[j]).clamp_min_(0)
        # Only the first reached rejection needs a residual distribution. On numerical
        # degeneracy, resolve the existing uniform using the exact FP32 integer masses.
        if bool(residual.sum() > 0):
            correction = torch.multinomial(residual, 1)
        else:
            token = _exact_correction(p[j], q[j], int(ids[j]), uniform[j], None)
            if token is None:
                accepted[j] = True
                continue
            correction = ids.new_tensor([token])
        return j, False, correction, torch.cat((ids[:j], correction))


@contextmanager
def stochastic_verifier(evaluator, temperature, eos):
    from deepspec.eval import base_evaluator as base
    from deepspec.eval.eagle3 import evaluator as eagle
    from deepspec.eval.dspark import draft_ops
    from deepspec.modeling.dspark import markov_head
    from deepspec.modeling.dspark.qwen3 import modeling as dspark
    from deepspec.utils.sampling import logits_to_probs, sample_tokens

    draws = MatchedDraws(temperature)
    stops = torch.tensor(sorted(eos), device=evaluator.device, dtype=torch.long)

    def verify_round(*, target_model, proposal, position_ids, start, past_key_values_target,
                     temperature, max_proposal_tokens, current_token_ids, stop_token_ids):
        ids = proposal.verify_input_ids
        width = proposal.draft_token_count
        if (temperature != draws.temperature or not 1 <= width <= max_proposal_tokens or ids.shape != (1, width + 1)
                or set(stop_token_ids) != eos or proposal.draft_probs is None):
            raise ValueError("Unexpected DeepSpec verifier input")
        # DeepSpec verifies the current anchor and the proposal in one target call.
        torch._assert_async((current_token_ids == ids[:, :1]).all(), "Proposal anchor differs")
        result = target_model(input_ids=ids, position_ids=position_ids[:, start:start + width + 1],
                              past_key_values=past_key_values_target, use_cache=True, output_hidden_states=True)
        p = logits_to_probs(result.logits, temperature)
        n, stopped, next_token, emitted = batch_verify(p[0], proposal.draft_probs[0], ids[0, 1:], stops)
        return base.VerificationResult(target_output=result, target_probs=p, accept_prefix_mask=None,
               accepted_draft_tokens=n, next_token=next_token, effective_proposal_length=n if stopped else width,
               terminated_by_stop_token=stopped, committed_tokens=emitted[None, :])

    with ExitStack() as stack:
        for module in (eagle, dspark, markov_head):
            if module.sample_tokens is not sample_tokens:
                raise ValueError("Pinned DeepSpec proposal-sampler binding changed")
            stack.enter_context(patch.object(module, "sample_tokens", draws.sample))
        for module in (eagle, draft_ops):
            if module.logits_to_probs is not logits_to_probs:
                raise ValueError("Pinned DeepSpec proposal-probability binding changed")
            stack.enter_context(patch.object(module, "logits_to_probs", draws.probabilities))
        stack.enter_context(patch.object(base, "verify_draft_tokens", verify_round))
        yield
        if draws.weights:
            raise ValueError("Unconsumed draft distributions remained after the response")


def generate(evaluator, prefix, eos, temperature):
    from contextlib import nullcontext
    evaluator.args.temperature = temperature
    widths = []
    native_propose = evaluator._propose

    def counted(**kwargs):
        proposal = native_propose(**kwargs)
        widths.append(proposal.draft_token_count)
        return proposal

    ids = torch.tensor([prefix], device=evaluator.device)
    # DeepSpec initializes dataset_metrics only in its dataset-level evaluator. A single response
    # has no calibration recorder; the learned confidence head and native proposal policy still run.
    calibration = (patch.object(evaluator, "confidence_head_recorder", None)
                   if hasattr(evaluator, "confidence_head_recorder") else nullcontext())
    with torch.inference_mode(), calibration, patch.object(evaluator, "_propose", counted), (
            stochastic_verifier(evaluator, temperature, set(eos)) if temperature else nullcontext()):
        result = evaluator.generate_one_sample(input_ids=ids, stop_token_ids=eos)
    tokens = result.output_ids[0].tolist()
    if tokens[:len(prefix)] != prefix or result.verify_count != len(widths):
        raise ValueError("Native decoder changed the input or lost a verifier call")
    output = tokens[len(prefix):]
    return output, visible_round_counts(widths, result.accepted_draft_lengths, result.acceptance_lengths, len(output))
