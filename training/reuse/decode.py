"""Greedy, batch-one verifier. A saved draft can be reused at most once.

A head row represents the next token after its input position. A correction
consumes one row just like an accepted proposal. Only Qwen commits tokens.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Block:
    ids: torch.Tensor  # [1, width], excludes the input token
    base: torch.Tensor | None  # [1, width, vocab], before the Markov head


def decide(proposal, target, eos, room):
    """Consume a matching prefix, then Qwen's first correction or bonus."""
    if len(target) != len(proposal) + 1 or room < 1:
        raise ValueError("One extra target row and positive remaining capacity required")
    for i, tok in enumerate(target):
        match = i < len(proposal) and tok == proposal[i]
        if not match or tok in eos or i + 1 == room:
            return i + int(match), i + 1, tok in eos
    raise AssertionError("Missing bonus")


def slot_bias(head, prev, slot):
    if hasattr(head, "bias_at_slot"):
        return head.bias_at_slot(prev, slot)
    return head.compute_step_bias(prev, None)


def decode_head(model, base, prev):
    """Fixed-width greedy DSpark. All transitions stay on device."""
    head = model.markov_head
    if head is None:
        return base.argmax(dim=-1)
    if getattr(head, "markov_head_type", None) != "vanilla":
        raise ValueError("Rejoin requires a first-order vanilla Markov head")
    out = []
    for slot, scores in enumerate(base.unbind(1)):
        prev = (scores + slot_bias(head, prev, slot)).argmax(dim=-1)
        out.append(prev)
    return torch.stack(out, dim=1)


def reuse(model, rule, block, consumed, anchor, target_ids, proposal):
    """Run after a rejected slot. The next proposal begins at saved row d.

    target_ids beyond the correction are predictions under a rejected history.
    They can guide the choice to speculate, but never enter the committed cache.
    """
    count = len(proposal) - consumed
    if rule == "fresh" or count <= 0 or block.base is None:
        return None
    if rule not in {"copy", "repair", "rejoin", "agreement", "supported"}:
        raise ValueError(f"Unknown reuse policy {rule}")
    suffix = block.ids[:, consumed:]
    if rule == "copy":
        return Block(suffix, None)
    tail = block.base[:, consumed:]
    if rule == "repair":
        return Block(decode_head(model, tail, anchor[:, 0]), None)
    # Check agreement of Qwen's counterfactual guesses with the old draft.
    # The first two positions make a stronger filter than a late isolated match.
    if rule in {"agreement", "supported"}:
        if count < 4 or proposal[consumed:consumed+2] != target_ids[consumed:consumed+2]:
            return None
        if rule == "agreement":
            return Block(suffix, None)
    if count < 4:
        return None
    first = decode_head(model, tail[:, :1], anchor[:, 0])
    # If the repaired head rejoins, induction on the previous token recovers
    # the entire greedy chain for these frozen base scores, at this precision.
    # A new pass through the backbone can of course produce different scores.
    return Block(suffix, None) if torch.equal(first, suffix[:, :1]) else None


class ParallelDraft:
    def __init__(self, model, policy, width=7):
        self.model, self.policy, self.width = model, policy, width

    def begin(self, tokens, output, positions, prefix_size):
        from transformers import DynamicCache
        self.pending = None
        self.cache = DynamicCache()
        self.positions = positions
        self.slices = []
        self.collect(output, prefix_size)

    def collect(self, output, length):
        self.slices.append(torch.cat(
            [output.hidden_states[i+1][:, :length] for i in self.model.target_layer_ids], dim=-1))

    def propose(self, tokens, start):
        from deepspec.eval.dspark.draft_ops import forward_dspark_draft_block
        if self.pending is not None:
            block, self.pending = self.pending, None
            return block, True
        ctx = self.slices[0] if len(self.slices) == 1 else torch.cat(self.slices, dim=1)
        self.slices.clear()
        if ctx.size(1) + self.cache.get_seq_length() != start:
            raise RuntimeError("Missing committed positions during drafter catch-up")
        noise = tokens.new_full((1, self.width), self.model.mask_token_id)
        noise[:, 0] = tokens[:, start]
        hidden = forward_dspark_draft_block(
            self.model, draft_input_ids=noise, position_ids=self.positions,
            past_key_values_draft=self.cache, target_hidden_states=ctx,
            start=start, block_size=self.width)
        base = self.model.compute_logits(hidden)
        return Block(decode_head(self.model, base, noise[:, 0]), base), False

    def update(self, output, block, proposal, target_ids, n, committed):
        self.collect(output, n)
        self.pending = reuse(self.model, self.policy, block, n, committed[:, -1:],
                             target_ids, proposal)


class EagleDraft:
    """Use the author's proposal and cache update with the common verifier."""

    def __init__(self, model):
        from deepspec.eval.eagle3 import Qwen3Eagle3Evaluator
        from types import SimpleNamespace
        self.api = Qwen3Eagle3Evaluator.__new__(Qwen3Eagle3Evaluator)
        self.api.args = SimpleNamespace(temperature=0.)
        self.api.draft_model = model
        if model.config.draft_num_hidden_layers != 1 or self.api.max_proposal_tokens != 7:
            raise ValueError("Unexpected EAGLE-3 checkpoint")

    def begin(self, tokens, output, positions, prefix_size):
        self.positions = positions
        self.ctx = self.api._init_context(initial_output=output, output_ids=tokens,
                                           position_ids=positions, num_input_tokens=prefix_size)

    def propose(self, tokens, start):
        prop = self.api._propose(context=self.ctx, output_ids=tokens, position_ids=self.positions,
                                 start=start, stop_token_ids=None)
        return Block(prop.verify_input_ids[:, 1:], None), False

    def update(self, output, block, proposal, target_ids, n, committed):
        from types import SimpleNamespace
        self.api._update(self.ctx, SimpleNamespace(target_output=output, committed_tokens=committed))


@torch.inference_mode()
def generate(target, prefix, draft, cap, eos, *, audit=False, shape_control=0):
    """Return token IDs and exact progress counters for a free-running greedy request.

    The control fills W speculative positions with a constant and consumes only
    the anchor row. This tests numerical drift with no drafter or acceptance.
    """
    from transformers import DynamicCache
    if cap < 1 or prefix.size(0) != 1 or (draft is not None and shape_control):
        raise ValueError("Invalid decode configuration")
    start = prefix.size(1)
    end = start + cap
    pad = getattr(draft, "verify_rows", 0)
    if pad not in (0, 16, 32):
        raise ValueError("Use the native chain width or a 16- or 32-row causal control")
    reserve = max(16, pad, getattr(draft, "width", 0))
    positions = torch.arange(end + reserve, device=prefix.device).unsqueeze(0)
    tokens = prefix.new_empty((1, end + reserve))
    tokens[:, :start] = prefix
    cache = getattr(target, "make_cache", DynamicCache)()
    prefill = target(input_ids=prefix, position_ids=positions[:, :start],
                     past_key_values=cache, use_cache=True, output_hidden_states=draft is not None,
                     logits_to_keep=1)
    tokens[:, start] = prefill.logits[:, -1].argmax(-1)
    first = int(tokens[0, start])
    ids, rounds = [first], []
    if first in eos or cap == 1:
        return ids, rounds
    if draft is not None:
        draft.begin(tokens, prefill, positions, start)
    del prefill
    save_discarded = getattr(draft, "save_discarded", None)
    while start + 1 < end:
        if cache.get_seq_length() != start:
            raise RuntimeError("Verifier prefix length differs")
        if draft is None:
            stop = start + 1 + shape_control
            if shape_control:
                tokens[:, start+1:stop].zero_()
        else:
            block, reused = draft.propose(tokens, start)
            k = block.ids.size(1)
            if (not (0 <= k <= 15 or (k in (23, 31) and reserve >= k+1))
                    or (k == 0 and not getattr(draft, "allow_empty", False))):
                raise ValueError("Unexpected proposal width")
            stop = start + k + 1
            if pad and k+1 > pad:
                raise ValueError("A padded verifier must contain the anchor and every proposal")
            tokens[:, start+1:stop] = block.ids
            if pad:
                # Causality hides the unused suffix from every real query. Exclude
                # those rows from decisions, accepted states and the next prefix.
                tokens[:, stop:start+pad].zero_()
                stop = start + pad
        out = target(input_ids=tokens[:, start:stop], position_ids=positions[:, start:stop],
                     past_key_values=cache, use_cache=True, output_hidden_states=draft is not None)
        best = out.logits.argmax(dim=-1)
        if pad:
            best = best[:, :k+1]
        if draft is None:
            tokens[:, start+1] = best[:, 0]
            tok = int(best[0, 0])
            ids.append(tok)
            start += 1
            if shape_control:
                cache.crop(start)
            if tok in eos:
                break
            continue
        decisions = torch.cat((block.ids, best), dim=1)[0].tolist()
        guesses, truth = decisions[:k], decisions[k:]
        accepted, n, stopped = decide(guesses, truth, eos, end - start - 1)
        ids.extend(truth[:n])
        tokens[:, start+1:start+1+n] = best[:, :n]
        cache.crop(start + n)
        # Store only integer metadata in timed requests. Audit traces preserve
        # original proposals and all verifier predictions for independent checks.
        rounds.append([k, accepted, n, int(reused)] + ([guesses, truth] if audit else []))
        if stopped or start + n + 1 == end:
            break
        draft.update(out, block, guesses, truth, n, tokens[:, start+1:start+1+n])
        if save_discarded is not None:
            # Row zero reads the committed anchor. Guess j is input to row j+1.
            # The last committed row predicted Qwen's correction and is excluded.
            save_discarded(block.ids[0, n-1:], best[0, n:])
        start += n
    if len(ids) > cap or (len(ids) < cap and ids[-1] not in eos):
        raise AssertionError("Invalid termination")
    return ids, rounds
