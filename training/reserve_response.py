"""Generate complete responses with one committed target cache per request."""
from __future__ import annotations

from copy import deepcopy
import math
from time import perf_counter

import torch
from torch.nn import functional as F

from .reserve_b import History, draw
from .reserve_teacher import QwenBranchTeacher
from .sampling_correction import verify_logits


class FP32OutputProjection(torch.nn.Module):
    """Reproject stored Qwen weights and backbone states in FP32, in vocabulary chunks."""

    chunk_size = 4096

    def __init__(self, native_head):
        super().__init__()
        self.register_buffer("weight", native_head.weight.detach().float(), persistent=False)
        bias = native_head.bias
        self.register_buffer("bias", None if bias is None else bias.detach().float(), persistent=False)

    def forward(self, hidden):
        if hidden.is_cuda and torch.backends.cuda.matmul.allow_tf32:
            raise RuntimeError("FP32 output projection requires TF32-disabled CUDA matrix multiplication")
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            states = hidden.float()
            logits = []
            for start in range(0, self.weight.shape[0], self.chunk_size):
                end = start + self.chunk_size
                bias = self.bias[start:end] if self.bias is not None else None
                logits.append(F.linear(states, self.weight[start:end], bias))
            return torch.cat(logits, dim=-1)


class ResponseTeacher(QwenBranchTeacher):
    """Use the serial reference head for direct prefill and a selected head for verification."""

    def __init__(self, reference, verifier, config):
        super().__init__(reference, config)
        self.verifier = verifier

    def verify(self, anchor, proposals):
        # Each request owns its teacher/cache. Both target views share the same backbone.
        reference = self.target
        self.target = self.verifier
        try:
            return super().verify(anchor, proposals)
        finally:
            self.target = reference


def configure_target_heads(target, config, *, reference_head="native", verifier_head="native"):
    """Build the benchmark's ordinary target and teacher without changing native model weights."""
    if reference_head not in {"native", "fp32"} or verifier_head not in {"native", "fp32"}:
        raise ValueError("Target heads must be native or fp32")
    if reference_head == verifier_head == "native":
        return target, QwenBranchTeacher(target, config)

    native_head = target.get_output_embeddings()
    projected_head = FP32OutputProjection(native_head)
    # Qwen's normal forward (including logits_to_keep) runs in both views. Only the
    # top-level output module changes. Share every original child, including the backbone.
    shared = {id(child): child for child in target.children()}
    shared[id(native_head)] = projected_head
    projected = deepcopy(target, shared)
    if projected.model is not target.model or projected.get_output_embeddings() is not projected_head:
        raise ValueError("Expected Qwen with a shared backbone and a separate top-level output head")
    reference = target if reference_head == "native" else projected
    verifier = target if verifier_head == "native" else projected
    teacher = QwenBranchTeacher(reference, config) if reference is verifier else ResponseTeacher(reference, verifier, config)
    return reference, teacher


def _validate(prompt, cap, mode, temperature):
    if not len(prompt) or cap < 1 or mode not in {"greedy", "stochastic"}:
        raise ValueError("Generation needs a prompt, a positive cap and a supported decode law")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("The sampling temperature must be finite and positive")


def _clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def _target_law(logits, mode, temperature):
    logits = logits.float()
    return logits / temperature if mode == "stochastic" and temperature != 1.0 else logits


def _propose(model, teacher, rows, anchor, mode, generator, eos):
    if getattr(model.c, "prefix_residual", "none") == "none":
        return model.head.propose(rows, anchor, mode, generator, eos)
    return model.head.propose(rows, anchor, mode, generator, eos, embed_tokens=teacher.embed)


def _result(output, eos, start, prefilled, first_token_at, end, rounds, *, initial_target_tokens=0,
            first_token_mode="speculative"):
    return {"completion_ids": output, "stop_reason": "eos" if output[-1] in eos else "cap",
            "committed_tokens": len(output), "prefill_seconds": prefilled - start,
            "decode_seconds": end - prefilled, "request_seconds": end - start,
            "ttft_seconds": first_token_at - start, "rounds": rounds,
            "initial_target_tokens": initial_target_tokens, "first_token_mode": first_token_mode}


@torch.inference_mode()
def qwen_response(target, prompt, *, cap, mode, temperature, eos, generator):
    """Run ordinary cached Qwen decoding, projecting only the last prefill state."""
    _validate(prompt, cap, mode, temperature)
    device = target.get_input_embeddings().weight.device
    output = []
    first_token_at = None
    start = _clock(device)
    ids = torch.tensor([prompt], device=device, dtype=torch.long)
    result = target(input_ids=ids, use_cache=True, logits_to_keep=1, return_dict=True)
    prefilled = _clock(device)
    while True:
        logits = _target_law(result.logits[0, -1], mode, temperature)
        token = draw(logits, mode, generator)
        if first_token_at is None:
            # Record when the first token is available to the host generation loop.
            first_token_at = _clock(device)
        output.append(token)
        if token in eos or len(output) == cap:
            break
        result = target(input_ids=ids.new_tensor([[token]]), past_key_values=result.past_key_values,
                        use_cache=True, logits_to_keep=1, return_dict=True)
    del result
    return _result(output, eos, start, prefilled, first_token_at, _clock(device), [],
                   initial_target_tokens=1, first_token_mode="direct")


@torch.inference_mode()
def reserve_response(model, teacher, prompt, *, cap, mode, temperature, eos, generator, profile=False,
                     first_token_mode="speculative"):
    """Refresh the draft bank every fourth verification and retain only committed target KV."""
    _validate(prompt, cap, mode, temperature)
    if first_token_mode not in {"speculative", "direct"}:
        raise ValueError("First-token mode must be speculative or direct")
    device = teacher.device
    rounds, output = [], []
    first_token_at = None
    initial_target_tokens = 0
    history = None
    step = 0
    start = _clock(device)
    try:
        if first_token_mode == "direct":
            logits, position = teacher.begin_full_prompt(prompt)
            prefilled = _clock(device)
            anchor = draw(_target_law(logits, mode, temperature), mode, generator)
            first_token_at = _clock(device)
            output.append(anchor)
            initial_target_tokens = 1
            del logits
        else:
            anchor, position = teacher.begin(prompt)
            prefilled = _clock(device)
        while len(output) < cap and (not output or output[-1] not in eos):
            tick = _clock(device) if profile else None
            remaining = cap - len(output)
            bank, positions = model(teacher, anchor, position, step, history)
            width = min(model.c.active, remaining)
            ids, q_logits = _propose(model, teacher, bank[:width], anchor, mode, generator, eos)
            drafted = _clock(device) if profile else None
            p_logits = _target_law(teacher.verify(anchor, ids), mode, temperature)
            result = verify_logits(ids, q_logits, p_logits, mode, eos, remaining, generator)
            # The first verified block is the first output available from this path.
            # Reuse this synchronization for phase profiling when requested.
            verified = _clock(device) if profile or first_token_at is None else None
            if first_token_at is None:
                first_token_at = verified
            record = {"cycle": len(rounds) // 4, "round": step + 1, "bank_rows": len(bank),
                      "proposed": len(ids), "reached": result.reached, "accepted": result.accepted,
                      "corrections": int(result.rejected),
                      "bonuses": len(result.emitted) - result.accepted - int(result.rejected),
                      "committed": len(result.emitted)}
            output.extend(result.emitted)
            if not result.terminal:
                # On both rejection and all-accept, the last emitted token is the next
                # unprocessed anchor. Its antecedent is the end of the cropped cache.
                rejected = teacher.commit(result.accepted, result.rejected)
                step = (step + 1) % 4
                history = History(bank, positions, ids, result.accepted, rejected) if step else None
                anchor = result.emitted[-1]
                position += len(result.emitted)
            if profile:
                record.update(draft_seconds=drafted - tick, verification_seconds=verified - drafted,
                              state_seconds=_clock(device) - verified)
            rounds.append(record)
            # Release vocabulary-sized branch logits before allocating the next block.
            del q_logits, p_logits
            if result.terminal:
                break
    finally:
        teacher.finish()
    return _result(output, eos, start, prefilled, first_token_at, _clock(device), rounds,
                   initial_target_tokens=initial_target_tokens, first_token_mode=first_token_mode)
