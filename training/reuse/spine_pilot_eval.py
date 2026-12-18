"""Measure held-out DSpine prefixes against streamed greedy Qwen continuations."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .artifacts import digest
from .fresh_reference import EOS
from .selection import consecutive
from .supervision import selection, validation_cut


def _propose(model, memory, anchor):
    """Rerank each shortlist using the anchor, then the last chosen token."""
    cfg, inj = model.cfg, model.injection
    positions = torch.arange(cfg.slots, device=anchor.device)[None] + len(memory)
    noisy = anchor.new_full((1, cfg.slots), cfg.mask_id)
    noisy[:, 0] = anchor
    hidden = F.embedding(noisy, model.embeddings)
    codes = F.embedding(noisy, model.transfer_codes)
    replace = torch.zeros(1, device=anchor.device, dtype=torch.bool)
    for i, layer in enumerate(model.layers):
        raw = layer(hidden, memory, positions)
        hidden = inj(raw, codes, i, replace)

    # Match DSpine.project, retaining the last layer's pre-write residual.
    scores = F.linear(model.norm(hidden[0, 1:]), model.head).float()
    candidates = scores.topk(cfg.top_k).indices.sort(-1).values
    raw = raw[0, 1:]
    receiver = inj.feature(raw, -1)
    previous, result = anchor, []
    finite = torch.isfinite(scores).all()
    for i, ids in enumerate(candidates):
        sender = model.transfer_codes[previous] * inj.scale
        refined = inj.write(raw[i:i+1], receiver[i:i+1], sender, -1)
        logits = F.linear(model.norm(refined), model.head[ids])
        finite = finite & torch.isfinite(logits).all()
        previous = ids[logits.argmax(-1)]
        result.append(previous)
    if not finite:
        raise ValueError("Nonfinite DSpine scores")
    return torch.cat(result)


def _window(model, teacher, prefix, limit):
    """Follow the streamed protocol in branch_confirm with device-local Qwen inputs."""
    ids = torch.tensor([prefix], device=teacher.get_input_embeddings().weight.device)
    pre = teacher.model(input_ids=ids[:, :-1], use_cache=True, output_hidden_states=True)
    cache = pre.past_key_values
    features = torch.cat([pre.hidden_states[i+1][0] for i in model.cfg.taps], -1)
    del pre
    device = model.head.device
    memory = model.hidden_norm(model.fc(features.to(device)))
    token = ids[:, -1:]
    proposal = _propose(model, memory, token[0].to(device))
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
    return proposal, proposal.new_tensor(truth)


@torch.inference_mode()
def evaluate(model, teacher, valid, count=32):
    """Count consecutive matches through EOS or the remaining recorded horizon.

    Diversity counts distinct full proposal tuples before truncation. The panel
    hash binds ordered row IDs, cuts, confirmed tokens and eligible lengths.
    """
    if type(count) is not int or not 1 <= count <= min(128, len(valid)):
        raise ValueError("Request between one and 128 available selection windows")
    width = model.cfg.slots - 1
    if width < 1:
        raise ValueError("Require at least one proposal slot")
    panel, blocks, events, references = [], set(), [], []
    training, teacher_training = model.training, teacher.training
    try:
        model.eval()
        teacher.eval()
        for index in selection(valid, 128)[:count]:
            row = valid[index]
            cut, = validation_cut(row, index)
            prefix = row["prompt_ids"] + row["completion_ids"][:cut]
            limit = min(width, len(row["completion_ids"]) - cut)
            if len(prefix) < 2 or limit < 1:
                raise ValueError("Require history, a confirmed anchor and a continuation")
            panel.append((index, row["id"], cut, digest(prefix), limit))
            proposal, truth = _window(model, teacher, prefix, limit)
            references.append(truth.tolist())
            blocks.add(tuple(proposal.tolist()))
            events.append(consecutive(proposal, truth))
    finally:
        model.train(training)
        teacher.train(teacher_training)
    hits, one, both, pairs, possible = torch.stack(events).sum(0).tolist()
    return dict(windows=count, matched=hits, possible=possible, mean=hits/count,
                first=[one, count], both=[both, pairs], distinct_blocks=len(blocks),
                width=width, panel_sha256=digest(panel), truth_sha256=digest(references),
                inference_rule=f"greedy top-{model.cfg.top_k} predecessor refinement",
                reference="streamed greedy Qwen, capped at remaining response length or EOS")
