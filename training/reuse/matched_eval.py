"""Compare four fresh seven-token chains on identical streamed Qwen references."""
from __future__ import annotations

import torch

from .artifacts import digest
from .fresh_reference import EOS
from .selection import consecutive
from .spine_pilot_eval import _propose
from .supervision import selection, validation_cut

WIDTH = 7


def spine_propose(model, teacher, pre, anchor):
    """Use the original DSpine pilot's greedy predecessor refinement."""
    features = torch.cat([pre.hidden_states[i+1][0] for i in model.cfg.taps], -1)
    memory = model.hidden_norm(model.fc(features.to(model.head.device)))
    return _propose(model, memory, anchor.to(model.head.device))


def _window(model, teacher, prefix, limit, propose):
    """Stream Qwen from its confirmed anchor and keep all proposed IDs out of its cache."""
    ids = torch.tensor([prefix], device=teacher.get_input_embeddings().weight.device)
    pre = teacher.model(input_ids=ids[:, :-1], use_cache=True, output_hidden_states=True)
    cache = pre.past_key_values
    token = ids[:, -1:]
    proposal = propose(model, teacher, pre, token[0].clone())
    del pre
    vocab = teacher.get_output_embeddings().weight.size(0)
    if (proposal.shape != (WIDTH,) or proposal.dtype != torch.long
            or proposal.device != ids.device or not ((proposal >= 0) & (proposal < vocab)).all()):
        raise ValueError("Expected seven valid proposal IDs on the teacher device")
    truth = []
    for _ in range(limit):
        out = teacher.model(input_ids=token, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        logits = teacher.get_output_embeddings()(out.last_hidden_state[:, -1:])
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite Qwen scores")
        token = logits.argmax(-1)
        truth.append(int(token.item()))
        if truth[-1] in EOS:
            break
    return proposal, truth


@torch.inference_mode()
def evaluate(model, teacher, valid, propose, count=32):
    """Count uninterrupted matches and distinct full blocks on the selection panel.

    Compare both hashes before comparing metrics. The panel hash covers ordered
    rows, cuts, confirmed prefixes and horizons. The truth hash covers the actual
    ordered greedy continuations, including any early EOS.
    """
    if type(count) is not int or not 1 <= count <= min(128, len(valid)):
        raise ValueError("Request between one and 128 available selection windows")
    panel, truths, blocks, events = [], [], set(), []
    training, teacher_training = model.training, teacher.training
    try:
        model.eval()
        teacher.eval()
        for index in selection(valid, 128)[:count]:
            row = valid[index]
            cut, = validation_cut(row, index)
            prefix = row["prompt_ids"] + row["completion_ids"][:cut]
            limit = min(WIDTH, len(row["completion_ids"]) - cut)
            if len(prefix) < 2 or limit < 1:
                raise ValueError("Require history, a confirmed anchor and a continuation")
            panel.append((index, row["id"], cut, digest(prefix), limit))
            proposal, truth = _window(model, teacher, prefix, limit, propose)
            blocks.add(tuple(proposal.tolist()))
            truths.append(truth)
            events.append(consecutive(proposal, proposal.new_tensor(truth)))
    finally:
        model.train(training)
        teacher.train(teacher_training)
    hits, one, both, pairs, possible = torch.stack(events).sum(0).tolist()
    return dict(windows=count, matched=hits, possible=possible, mean=hits/count,
                first=[one, count], both=[both, pairs], distinct_blocks=len(blocks),
                width=WIDTH, panel_sha256=digest(panel), truth_sha256=digest(truths),
                inference_rule="fresh seven-token greedy chain",
                reference="streamed greedy Qwen, capped at remaining response length or EOS")
