"""Exact verification and branch-conditioned, on-policy four-round training."""
from dataclasses import dataclass

import torch

from .reserve_b import History, draw


@dataclass
class Outcome:
    emitted: list
    accepted: int
    reached: int
    rejected: bool
    terminal: bool


@torch.no_grad()
def verify(proposals, q_logits, p_logits, mode, eos, remaining, generator):
    """p contains one conditional per proposal plus the full-acceptance bonus."""
    if len(proposals) < 1 or len(proposals) > remaining or len(p_logits) != len(proposals) + 1:
        raise ValueError("Invalid branch width or missing bonus row")
    emitted = []
    for j, token in enumerate(proposals.tolist()):
        if mode == "greedy":
            fallback = int(p_logits[j].argmax())
            accept = token == fallback
        elif mode == "stochastic":
            # Use the same FP32 softmax used to sample q; accumulate residuals in FP64.
            p = p_logits[j].float().softmax(-1).double()
            q = q_logits[j].float().softmax(-1).double()
            ratio = (p[token] / q[token]).clamp(max=1)
            accept = bool(torch.rand((), device=q.device, generator=generator, dtype=torch.float64) < ratio)
            if not accept:
                residual = (p - q).clamp_min(0)
                if not bool(residual.sum() > 0):
                    raise FloatingPointError("Rejection produced an empty positive residual")
                fallback = int(torch.multinomial(residual, 1, generator=generator))
        else:
            raise ValueError("Unknown verifier mode")
        if not accept:
            emitted.append(fallback)
            return Outcome(emitted, j, j + 1, True, fallback in eos or len(emitted) == remaining)
        emitted.append(token)
        if token in eos or len(emitted) == remaining:
            return Outcome(emitted, j + 1, j + 1, False, True)
    bonus = draw(p_logits[-1], mode, generator)
    emitted.append(bonus)
    return Outcome(emitted, len(proposals), len(proposals), False, bonus in eos or len(emitted) == remaining)


@dataclass
class Cycle:
    loss: torch.Tensor
    emitted: list
    accepted: list
    reached: list
    widths: list
    queries: list
    loss_rows: int


def train_cycle(model, teacher, prompt, *, generator, eos=(), mode="greedy",
                phase="joint", max_new_tokens=32, temperature=1., target_logits_fn=None):
    """Average forward KL on reached rows; warmup uses every actual branch row of F.

    target_logits_fn(prefix_ids, logits) optionally implements deployment processors.
    Each invocation sees only the actual antecedent of the corresponding target row.
    Greedy uses ordinary finite-temperature soft labels and argmax verification.
    """
    if phase not in {"warmup", "joint"} or max_new_tokens <= 0 or temperature <= 0:
        raise ValueError("Invalid training phase, output cap or soft-target temperature")
    anchor, position = teacher.begin(prompt)
    emitted, accepted, reached, widths, queries = [], [], [], [], []
    prefix = [int(i) for i in prompt]
    eos = frozenset(eos)
    history, total, count = None, None, 0
    try:
        for step in range(1 if phase == "warmup" else 4):
            remaining = max_new_tokens - len(emitted)
            bank, positions = model(teacher, anchor, position, step, history)
            width = min(model.c.active, remaining)
            ids, q_logits = model.head.propose(bank[:width], anchor, mode, generator, eos)
            with torch.no_grad():
                raw = teacher.verify(anchor, ids)
                p_logits = raw / temperature
                if target_logits_fn is not None:
                    branch_ids = ids.tolist()
                    p_logits = torch.stack([target_logits_fn(prefix + branch_ids[:i], row)
                                            for i, row in enumerate(p_logits)])
                outcome = verify(ids, q_logits, p_logits, mode, eos, remaining, generator)
                scored = len(ids) if phase == "warmup" else outcome.reached
                logp = p_logits[:scored].float().log_softmax(-1)
                p = logp.exp()
                # Filtered-out target tokens carry zero mass, including their entropy.
                entropy_term = torch.where(p > 0, p * logp, 0.).sum()
            loss = entropy_term - (p * q_logits[:scored].float().log_softmax(-1)).sum()
            total = loss if total is None else total + loss
            count += scored
            emitted.extend(outcome.emitted)
            prefix.extend(outcome.emitted)
            accepted.append(outcome.accepted)
            reached.append(outcome.reached)
            widths.append(len(ids))
            queries.append(len(bank))
            if outcome.terminal or phase == "warmup" or step == 3:
                break
            rejected = teacher.commit(outcome.accepted, outcome.rejected)
            history = History(bank, positions, ids.detach(), outcome.accepted, rejected)
            position += len(outcome.emitted)
            anchor = outcome.emitted[-1]
    finally:
        teacher.finish()
    return Cycle(total / count, emitted, accepted, reached, widths, queries, count)
