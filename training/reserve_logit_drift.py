"""Compare verifier and serial Qwen conditionals at identical token prefixes outside timing."""

import torch

from .reserve_b import History
from .reserve_response import _propose, _target_law, _validate
from .reserve_rollout import verify


@torch.inference_mode()
def measure_drift(model, teacher, prompt, *, cap, mode, temperature, eos, generator, max_rounds=6):
    """Follow the verifier's trajectory, comparing all proposal conditionals and bonus rows."""
    _validate(prompt, cap, mode, temperature)
    if max_rounds < 1:
        raise ValueError("The drift diagnostic requires at least one round.")
    target, device = teacher.target, teacher.device
    prompt_ids = torch.tensor([prompt], dtype=torch.long, device=device)
    serial = target(input_ids=prompt_ids, use_cache=True, logits_to_keep=1, return_dict=True)
    rounds = rows = mismatches = 0
    total_tv = peak_tv = peak_delta = 0.
    committed = []
    history = None
    try:
        anchor, position = teacher.begin(prompt)
        for r in range(max_rounds):
            step = r % 4
            remaining = cap - len(committed)
            bank, positions = model(teacher, anchor, position, step, history)
            proposals, draft_logits = _propose(model, teacher, bank[:min(model.c.active, remaining)],
                                               anchor, mode, generator, eos)
            raw = teacher.verify(anchor, proposals)
            verifier_law = _target_law(raw, mode, temperature)
            for j, logits in enumerate(raw):
                if j:
                    serial = target(input_ids=proposals[j-1:j].view(1, 1), past_key_values=serial.past_key_values,
                                    use_cache=True, logits_to_keep=1, return_dict=True)
                reference = serial.logits[0, -1].float()
                reference_law = _target_law(reference, mode, temperature)
                # Compare the FP32 categorical weights that the sampler consumes.
                p = verifier_law[j].softmax(-1).double()
                q = reference_law.softmax(-1).double()
                tv = ((p / p.sum() - q / q.sum()).abs().sum() / 2).item()
                delta = (logits.float() - reference).abs().max().item()
                if not (0 <= tv <= 1.0000001 and delta < float("inf")):
                    raise FloatingPointError("The target returned nonfinite logits or probabilities.")
                total_tv += tv
                peak_tv = max(peak_tv, tv)
                peak_delta = max(peak_delta, delta)
                mismatches += int(logits.argmax() != reference.argmax())
                rows += 1
            outcome = verify(proposals, draft_logits, verifier_law, mode, eos, remaining, generator)
            committed.extend(outcome.emitted)
            rounds += 1
            if outcome.terminal or rounds == max_rounds:
                break
            rejected = teacher.commit(outcome.accepted, outcome.rejected)
            position += len(outcome.emitted)
            anchor = outcome.emitted[-1]
            history = History(bank, positions, proposals, outcome.accepted, rejected) if (r + 1) % 4 else None
            # Both caches now end before the correction or bonus. Serial decoding processes
            # this anchor immediately to provide the first conditional of the next round.
            serial.past_key_values.crop(position)
            serial = target(input_ids=prompt_ids.new_tensor([[anchor]]), past_key_values=serial.past_key_values,
                            use_cache=True, logits_to_keep=1, return_dict=True)
    finally:
        teacher.finish()
    return {"rounds": rounds, "conditional_rows": rows, "argmax_mismatches": mismatches,
            "mean_total_variation": total_tv / rows, "max_total_variation": peak_tv,
            "max_abs_logit_delta": peak_delta, "committed_ids": committed}
