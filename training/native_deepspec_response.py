"""Measure native DeepSpec requests with the project's full-distribution stochastic verifier."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
import math
from unittest.mock import patch

import torch

from .sampling_correction import verify_weights as batch_verify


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
