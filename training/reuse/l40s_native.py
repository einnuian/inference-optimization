"""Run native draft objectives with Qwen and the trainable model on separate GPUs."""
from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..acquire_released import checked_source, load_catalog
from ..native_baselines import NativeObjective, PE_CONFIG, peagle_prediction_mask


def _on(device):
    return torch.cuda.device(device) if device.type == "cuda" else nullcontext()


def _sources(root, method):
    pins = load_catalog()["sources"]
    key = "speculators" if method == "peagle" else "deepspec"
    src = Path(root) / "sources" / key
    checked_source(src, pins[key])
    path = src / "src" if key == "speculators" else src
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    loaded = sys.modules.get(key)
    if loaded is not None and not Path(loaded.__file__).resolve().is_relative_to(path.resolve()):
        raise RuntimeError(f"{key} was imported from another checkout")
    return src


def _qwen3_peagle_config(snapshot):
    """Apply the published Qwen3 P-EAGLE layer settings to the local base config."""
    # inference-optimization/Qwen3-8B-speculators.peagle-qwen3arch-ckpt4
    # config.json at 8132772cc7717108ad12b111351bd5e684dbaaac
    raw = json.loads(PE_CONFIG.read_text())
    raw["draft_vocab_size"] = 32000
    raw["speculators_config"]["verifier"]["name_or_path"] = str(snapshot)
    layers = raw["transformer_layer_config"]
    for field in ("pretraining_tp", "mlp_bias"):
        layers.pop(field, None)
    # Selecting Qwen3 creates attention q_norm and k_norm in all four layers.
    layers.update(model_type="qwen3", bos_token_id=None, eos_token_id=None,
                  max_window_layers=28, sliding_window=None, use_sliding_window=False)
    return raw


def _validate_independent(draft, teacher):
    """Check before moving the draft so an alias cannot relocate Qwen's weights."""
    def key(x):
        return x.device, x.untyped_storage().data_ptr()

    protected = {key(t) for t in (*teacher.parameters(), *teacher.buffers()) if t.numel()}
    if any(key(t) in protected for t in (*draft.parameters(), *draft.buffers()) if t.numel()):
        raise ValueError("The draft shares storage with Qwen")


@torch.no_grad()
def _features(teacher, taps, ids, mask, device, peagle=False):
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape != mask.shape or ids.shape[1] < 2:
        raise ValueError("Expected one unpadded conversation with a matching loss mask")
    if ids.device != mask.device or ids.dtype != torch.long or mask.dtype != torch.long:
        raise ValueError("Token IDs and loss mask must be long tensors on the teacher device")
    backbone = teacher.model
    last = len(backbone.layers) - 1
    needed = set(taps) | ({last} if peagle else set())
    if not taps or min(needed) < 0 or max(needed) > last:
        raise ValueError("Invalid decoder tap")
    hooks, captured = [], {}

    def receive(index):
        def save(_layer, _inputs, output):
            captured[index] = output[0] if isinstance(output, tuple) else output
        return save

    with _on(ids.device):
        try:
            for i in sorted(needed):
                hooks.append(backbone.layers[i].register_forward_hook(receive(i)))
            result = backbone(input_ids=ids, use_cache=False, output_hidden_states=False)
            # DeepSpec consumes normalized final states. P-EAGLE owns its frozen RMSNorm.
            final = captured[last] if peagle else result.last_hidden_state
            aux = torch.cat([captured[i] for i in taps], dim=-1)
        finally:
            for hook in hooks:
                hook.remove()

    ids, mask, aux, final = (x.to(device) for x in (ids, mask, aux, final))
    if not peagle:
        return dict(input_ids=ids, attention_mask=torch.ones_like(ids), loss_mask=mask,
                    target_hidden_states=aux, target_last_hidden_states=final)

    from speculators.models.eagle3.data import shift_batch
    length = ids.size(1)
    shifted = shift_batch(dict(input_ids=ids[0], hidden_states=aux[0],
                               verifier_last_hidden_states=final[0],
                               loss_mask=peagle_prediction_mask(mask[0]),
                               lengths=torch.tensor([length], device=device),
                               position_ids=torch.arange(length, device=device)))
    batch = {k: v.unsqueeze(0) for k, v in shifted.items() if k != "lengths"}
    batch["document_ids"] = torch.zeros_like(batch["input_ids"])
    return batch


def _tiled(fn, logits, targets, rows=128):
    """Checkpoint only the independent row losses, preserving the native global reduction."""
    losses = []
    for x, y in zip(logits.split(rows, dim=1), targets.split(rows, dim=1)):
        if torch.is_grad_enabled() and x.requires_grad:
            loss = checkpoint(fn, x, y, use_reentrant=False, preserve_rng_state=False)
        else:
            loss = fn(x, y)
        losses.append(loss)
    return torch.cat(losses, dim=1)


def _kl(logits, targets):
    from speculators.models.metrics import kl_div_loss
    return _tiled(kl_div_loss, logits, targets)


def _save_logits(draft, teacher_device, method):
    """Park large saved vocabulary activations on the frozen teacher's device.

    EAGLE-3's seven Triton backward kernels retain logits. Their fp32 target
    windows already share a single storage, which stays on the draft device.
    """
    device = next(draft.parameters()).device
    if device == teacher_device or device.type != "cuda" or method == "peagle":
        return nullcontext()
    weights = {p.untyped_storage().data_ptr() for p in draft.parameters()}

    def pack(t):
        if (t.device == device and t.ndim >= 2 and t.shape[-1] == draft.config.vocab_size
                and t.nbytes >= 128 * 1024**2 and t.untyped_storage().data_ptr() not in weights
                and (method == "dspark" or t.dtype == torch.bfloat16)):
            return (t.detach().to(teacher_device),)
        return t.detach()

    def unpack(saved):
        return saved[0].to(device) if isinstance(saved, tuple) else saved

    return torch.autograd.graph.saved_tensors_hooks(pack, unpack)


class SplitNative(NativeObjective):
    def __init__(self, method, teacher, snapshot, root, device, token_counts=None):
        if method not in ("dspark", "eagle3", "peagle"):
            raise ValueError(f"Unsupported native drafter {method}")
        src = _sources(root, method)
        if method == "peagle" and token_counts is not None:
            nn.Module.__init__(self)
            self.method = method
            self._reduced_peagle(snapshot, token_counts)
        else:
            super().__init__(method, teacher, src, snapshot)
        if method == "peagle":
            self.cod["loss_config"] = {"kl_div": (_kl, 1.0)}
        _validate_independent(self.draft, teacher)
        self.draft.to(device=device, dtype=torch.bfloat16)
        self.train()

    def _reduced_peagle(self, snapshot, token_counts):
        from speculators.models.peagle.config import PEagleSpeculatorConfig
        from speculators.models.peagle.core import PEagleDraftModel
        from speculators.train.vocab_mapping import build_vocab_mappings_from_distribution

        raw = _qwen3_peagle_config(snapshot)
        size = raw["transformer_layer_config"]["vocab_size"]
        counts = torch.as_tensor(token_counts, device="cpu")
        if (counts.shape != (size,) or counts.dtype == torch.bool or counts.is_floating_point()
                or counts.is_complex() or (counts < 0).any() or not counts.any()):
            raise ValueError("P-EAGLE requires one nonnegative frequency per training vocabulary token")
        cfg = PEagleSpeculatorConfig.from_dict(raw)
        cfg.transformer_layer_config._attn_implementation = "simple_flex_attention"
        self.draft = PEagleDraftModel(cfg)
        d2t, t2d = build_vocab_mappings_from_distribution(
            {i: n for i, n in enumerate(counts.tolist()) if n}, raw["draft_vocab_size"], size)
        self.draft.load_vocab_mappings(t2d, d2t)
        self.draft.load_verifier_weights()
        self.taps = [idx - 1 for idx in raw["eagle_aux_hidden_state_layer_ids"]]
        self.cod = {name: raw[name] for name in ("num_depths", "down_sample_ratio", "down_sample_ratio_min")}

    def forward(self, teacher, ids, mask, progress):
        # Method schedules and gradient accumulation live in the common trainer.
        del progress
        device = next(self.draft.parameters()).device
        with _on(device):
            batch = _features(teacher, self.taps, ids, mask, device, self.method == "peagle")
            with _save_logits(self.draft, ids.device, self.method):
                loss = super().forward(batch)
            if self.method != "peagle":
                from deepspec.utils.metrics import reset
                reset()
        return loss

    objective = forward


def build(method, teacher, snapshot, root, device, *, token_counts=None):
    """Initialize independent draft parameters and preserve the frozen teacher."""
    return SplitNative(method, teacher, snapshot, root, device, token_counts)
