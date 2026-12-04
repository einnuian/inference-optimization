"""Initialize native Qwen draft models and train against one frozen-teacher pass."""
import json
from pathlib import Path

import torch
from torch import nn

from .training_measurements import native_counts


PE_RELEASE = "9cb73539f7c6cea840c46f5a8f09180dafd2f574"
PE_CONFIG = Path(__file__).with_name("peagle_qwen3_8b_config.json")


def peagle_prediction_mask(assistant_mask):
    """Score a consumed assistant token only when its successor is in the same answer."""
    valid = torch.zeros_like(assistant_mask)
    valid[..., :-1] = assistant_mask[..., :-1] & assistant_mask[..., 1:]
    return valid


VALIDATION_WEIGHT = {
    "peagle": "valid sampled P-EAGLE positions across depths",
    "eagle3": "unpadded batch times sequence length shared by all native TTT depth losses",
    "dflash": "sum of valid sampled block-slot weights after native position decay",
    "dspark": "sum of valid sampled block-slot weights shared by CE, L1 and confidence BCE",
}


def native_validation_weight(method, batch, result=None, loss_decay_gamma=None):
    if method == "peagle":
        return result["full_acc_total"]
    if method == "eagle3":
        return batch["loss_mask"].numel()
    slots = result.eval_mask.float()
    if loss_decay_gamma is not None and loss_decay_gamma > 0:
        depth = torch.arange(slots.shape[-1], device=slots.device, dtype=torch.float32)
        slots = slots * torch.exp(-depth / loss_decay_gamma)
    return slots.sum()


class NativeObjective(nn.Module):
    def __init__(self, method, teacher, deepspec_root, snapshot, smoke_anchors=None):
        super().__init__()
        self.method = method
        if method == "peagle":
            from speculators.models.peagle.config import PEagleSpeculatorConfig
            from speculators.models.peagle.core import PEagleDraftModel

            raw_config = json.loads(PE_CONFIG.read_text())
            raw_config["speculators_config"]["verifier"]["name_or_path"] = str(snapshot)
            cfg = PEagleSpeculatorConfig.from_dict(raw_config)
            cfg.transformer_layer_config._attn_implementation = "simple_flex_attention"
            self.draft = PEagleDraftModel(cfg)
            self.draft.load_vocab_mappings(None, None)
            self.draft.load_verifier_weights()
            self.taps = [idx - 1 for idx in raw_config["eagle_aux_hidden_state_layer_ids"]]
            self.cod = dict(num_depths=raw_config["num_depths"],
                            down_sample_ratio=raw_config["down_sample_ratio"],
                            down_sample_ratio_min=raw_config["down_sample_ratio_min"])
            if smoke_anchors is not None:
                self.cod["max_anchors"] = smoke_anchors
        else:
            from deepspec.utils import load_config
            from deepspec.modeling.dspark.qwen3 import Qwen3DSparkModel
            from deepspec.modeling.dspark.qwen3.config import build_draft_config as ds_config
            from deepspec.modeling.eagle3.qwen3 import Qwen3Eagle3Model
            from deepspec.modeling.eagle3.qwen3.config import build_draft_config as e3_config

            cfg_path = Path(deepspec_root) / "config" / method / f"{method}_qwen3_8b.py"
            self.recipe = load_config(cfg_path).model
            self.recipe.target_model_name_or_path = str(snapshot)
            self.taps = list(self.recipe.target_layer_ids)
            if method == "eagle3":
                config = e3_config(target_config=teacher.config, model_args=self.recipe)
                self.draft = Qwen3Eagle3Model(config)
            else:
                if smoke_anchors is not None:
                    self.recipe.num_anchors = smoke_anchors
                config = ds_config(target_config=teacher.config, model_args=self.recipe)
                self.draft = Qwen3DSparkModel(config)
            self.draft.initialize_embeddings_and_head(
                embed_tokens=teacher.get_input_embeddings(),
                lm_head=teacher.get_output_embeddings(), freeze=True)

    def features(self, teacher, row, device):
        prefix, answer = row["prompt_ids"], row["completion_ids"]
        ids = torch.tensor([prefix + answer], dtype=torch.long, device=device)
        mask = torch.tensor([row["assistant_loss_mask"]], dtype=torch.long, device=device)
        # DeepSpec hooks decoder outputs. P-EAGLE's final feature precedes RMSNorm
        # because its native forward applies the frozen verifier norm itself.
        backbone = teacher.model
        final_idx = len(backbone.layers) - 1
        needed = self.taps + ([final_idx] if self.method == "peagle" else [])
        captured = {}

        def capture(index):
            def receive(module, args, output):
                captured[index] = output[0] if isinstance(output, tuple) else output
            return receive

        hooks = [backbone.layers[i].register_forward_hook(capture(i)) for i in needed]
        try:
            with torch.no_grad():
                out = backbone(input_ids=ids, use_cache=False, output_hidden_states=False)
                aux = torch.cat([captured[i] for i in self.taps], dim=-1)
                final = captured[final_idx] if self.method == "peagle" else out.last_hidden_state
        finally:
            for hook in hooks:
                hook.remove()
        if self.method == "peagle":
            from speculators.models.eagle3.data import shift_batch

            n = ids.shape[1]
            shifted = shift_batch({"input_ids": ids[0], "hidden_states": aux[0],
                                   "verifier_last_hidden_states": final[0], "loss_mask": peagle_prediction_mask(mask[0]),
                                   "lengths": torch.tensor([n], device=device),
                                   "position_ids": torch.arange(n, device=device)})
            batch = {k: v.unsqueeze(0) for k, v in shifted.items() if k != "lengths"}
            batch["document_ids"] = torch.zeros_like(batch["input_ids"])
            return batch
        return {"input_ids": ids, "loss_mask": mask, "attention_mask": torch.ones_like(ids),
                "target_hidden_states": aux, "target_last_hidden_states": final}

    def forward(self, batch):
        if self.method == "peagle":
            _, loss, metrics = self.draft(**batch, **self.cod)
            if not self.training:
                self.validation_weight = native_validation_weight(self.method, batch, metrics)
            self.last_work = native_counts(self.method, batch, metrics, self.cod["num_depths"])
            return loss
        if self.method == "eagle3":
            from deepspec.modeling.eagle3.loss import compute_eagle3_loss

            if not self.training:
                self.validation_weight = native_validation_weight(self.method, batch)
            self.last_work = native_counts(self.method, batch, None, self.recipe.ttt_length)
            return compute_eagle3_loss(model=self.draft, batch=batch,
                                       ttt_length=self.recipe.ttt_length,
                                       step_loss_decay=self.recipe.step_loss_decay)
        from deepspec.modeling.dspark.loss import compute_dspark_loss

        outputs = self.draft(input_ids=batch["input_ids"], loss_mask=batch["loss_mask"],
                             target_hidden_states=batch["target_hidden_states"],
                             target_last_hidden_states=batch["target_last_hidden_states"])
        if not self.training:
            self.validation_weight = native_validation_weight(self.method, batch, outputs, self.recipe.loss_decay_gamma)
        self.last_work = native_counts(self.method, batch, outputs)
        return compute_dspark_loss(outputs=outputs, ce_loss_alpha=self.recipe.ce_loss_alpha,
                                   l1_loss_alpha=self.recipe.l1_loss_alpha,
                                   confidence_head_alpha=self.recipe.confidence_head_alpha,
                                   loss_decay_gamma=self.recipe.loss_decay_gamma)
