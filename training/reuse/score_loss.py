"""One frozen Qwen pass supplies identical targets for three Compact students."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..refresh_warmup import sample_cuts
from .compact import Config
from .score_context import extract
from .shortlist_loss import Window
from .supervision import positions, loss_and_stats


@dataclass
class Reply:
    states: list
    full: Window
    cuts: list
    tokens: int


@torch.no_grad()
def prepare(target, row, cursor, config=Config()):
    p, a = row["prompt_ids"], row["completion_ids"]
    head = target.get_output_embeddings()
    if config.slots != 7 or head.weight.requires_grad or head.bias is not None:
        raise ValueError("Require seven positions and a frozen bias-free readout")
    ids = torch.tensor(p+a, device=head.weight.device)
    cuts = sample_cuts(len(a), 64, 42, cursor)
    anchors, index, valid = positions(len(p), len(a), cuts, 7, ids.device)
    out = target.model(input_ids=ids[None], use_cache=False, output_hidden_states=True)
    states = extract(out, config)
    hidden = states[-1][index]
    previous = target.get_input_embeddings()(ids[index])
    full = Window(anchors, previous, hidden, ids[index+1], valid, head(hidden))
    return Reply(states, full, cuts, len(ids))


def objective(student, head, reply):
    window = reply.full
    memory = student.memory(reply.states)
    pred = student(memory, window.anchors, window.previous[:, 0])
    draft = head(pred) + student.correction_for(window.previous, pred)
    return loss_and_stats(pred, draft, window.hidden, window.teacher, window.actual, window.valid)
