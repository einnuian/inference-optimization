"""Frozen Qwen adapter that exposes only the committed native cache to the drafter."""
import torch


class QwenBranchTeacher:
    def __init__(self, target, config):
        self.target = target.eval().requires_grad_(False)
        self.backbone = target.model
        self.config = config
        target_config = target.config
        geometry = (target_config.hidden_size, target_config.num_key_value_heads,
                    target_config.head_dim, target_config.vocab_size)
        if geometry != (config.target_width, config.n_kv, config.head_dim, config.vocab):
            raise ValueError(f"Qwen geometry does not match the drafter: {geometry}")
        self.layers = self.backbone.layers
        if max(*config.refresh_layers, config.recurrent_layer) >= len(self.layers):
            raise ValueError("A configured native-KV layer exceeds the Qwen layer count")
        if config.taps > len(self.layers):
            raise ValueError("The feature mix exceeds the Qwen layer count")
        self.device = target.get_input_embeddings().weight.device
        self.rotary = self.backbone.rotary_emb
        self.cache = None
        self.last_clean = None
        self.pending = False
        self.branch_features = None
        self.anchor_position = None

    def embed(self, ids):
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        return self.target.get_input_embeddings()(ids).detach()

    @torch.no_grad()
    def _forward(self, ids, prefill):
        hidden = []
        def collect(module, inputs, output):
            row = output[0] if isinstance(output, tuple) else output
            hidden.append(row[0, -1:].clone() if prefill else row[0].detach())
        handles = [layer.register_forward_hook(collect) for layer in self.layers[-self.config.taps:]]
        try:
            output = self.backbone(input_ids=ids.view(1, -1), use_cache=True,
                                   past_key_values=self.cache, return_dict=True)
        finally:
            for hook in handles:
                hook.remove()
        self.cache = output.past_key_values
        return output.last_hidden_state[0], torch.stack(hidden)

    def begin(self, prompt):
        ids = torch.as_tensor(prompt, dtype=torch.long, device=self.device)
        if ids.ndim != 1 or not len(ids):
            raise ValueError("The target requires one unpadded, nonempty prompt")
        self.cache = self.last_clean = self.branch_features = None
        self.pending = False
        self.anchor_position = len(ids) - 1
        if len(ids) > 1:
            _, features = self._forward(ids[:-1], prefill=True)
            self.last_clean = features[:, -1].contiguous()
        return int(ids[-1]), self.anchor_position

    def begin_full_prompt(self, prompt):
        """Cache the full prompt and return its next-token logits and next anchor position."""
        ids = torch.as_tensor(prompt, dtype=torch.long, device=self.device)
        if ids.ndim != 1 or not len(ids):
            raise ValueError("The target requires one unpadded, nonempty prompt")
        self.cache = self.last_clean = self.branch_features = None
        self.pending = False
        self.anchor_position = len(ids)
        states, features = self._forward(ids, prefill=True)
        self.last_clean = features[:, -1].contiguous()
        # Match ordinary Qwen's [batch, one position, hidden] output-head input.
        logits = self.target.get_output_embeddings()(states[-1:].unsqueeze(0))[0, -1].float()
        return logits, self.anchor_position

    def native(self, layer, window):
        if self.pending:
            raise RuntimeError("Verifier KV must be cropped before drafting")
        if self.cache is None:
            return None
        if hasattr(self.cache, "layers"):
            entry = self.cache.layers[layer]
            k, v = entry.keys, entry.values
        else:
            k, v = self.cache[layer]
        if k.shape[-2] != self.anchor_position:
            raise RuntimeError("KV must end immediately before the current anchor")
        start = 0 if window is None else max(0, self.anchor_position - window)
        return k[:, :, start:], v[:, :, start:]

    @torch.no_grad()
    def verify(self, anchor, proposals):
        if self.pending:
            raise RuntimeError("The previous verification still awaits commit")
        ids = torch.cat((proposals.new_tensor([anchor]), proposals))
        states, self.branch_features = self._forward(ids, prefill=False)
        self.pending = True
        return self.target.get_output_embeddings()(states).float()

    def commit(self, accepted, has_rejection):
        if not self.pending:
            raise RuntimeError("No verifier feature rows are pending")
        features = self.branch_features
        if not 0 <= accepted < features.shape[1]:
            raise ValueError("Invalid accepted count")
        self.last_clean = features[:, accepted].clone()
        self.anchor_position += accepted + 1
        self.cache.crop(self.anchor_position)
        rejected = features[:, accepted + 1:].clone() if has_rejection else None
        self.branch_features = None
        self.pending = False
        return rejected

    def finish(self):
        self.pending = False
        self.cache = self.last_clean = self.branch_features = None
