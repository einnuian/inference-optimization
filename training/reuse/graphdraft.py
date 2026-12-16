"""Static context and CUDA replay for the frozen Qwen draft backbones.

Each step writes the accepted context and the next proposal in a single KV
projection. Surplus input rows go to scratch addresses beyond attention's
capacity. The verifier alone chooses which positions become history.
"""
from __future__ import annotations

import torch

from .decode import Block, ParallelDraft, decode_head
from .extension import visibility
from .mtp_tree import MarkovTree, MTP_TREES, TREE_SHAPES
from .static import attention, rotate
from .temperature import SETTINGS, Setting
from .tree import MODES, Proposal, TreeDraft

WINDOW = 16
DEEP = {"dspark", "dflash-deepspec"}
HORIZONS = (15, 23, 31)
LINEAR = {f"graph-{d}": d for d in HORIZONS}
GRID_CHAIN = {f"graph-grid-{d}": d for d in HORIZONS}
FRONTIER = {f"graph-tree-four-d{d}-flex-shared": d for d in HORIZONS}

# All six treatments compute the entire 31-position grid. Only the tree
# search sees a truncation. Preserve the original temperature study's arms.
LONG_SPINE = {
    f"graph-tree-best31-d31-first{d}{suffix}-flex-shared":
        Setting("graph-tree-best31-flex-shared", d, 31, t)
    for d in (15, 23, 31) for suffix, t in (("", 1.), ("-t20", 2.))
}

MID_SPINE = {
    f"graph-tree-best31-d23{suffix}-flex-shared":
        Setting("graph-tree-best31-flex-shared", 23, 31, t)
    for suffix, t in (("", 1.), ("-t20", 2.))
}

# Compute the same grid at each depth. Only the number of selected nodes
# and the corresponding verification graph change within a width comparison.
WIDE_SPINE = {
    f"graph-tree-best{n}-d{d}-flex-shared":
        Setting("graph-tree-best31-flex-shared", d, n, 1.)
    for d in (23, 31) for n in (47, 63)
}


def layout(pos, cursor, count, capacity, pattern):
    """Expose the prefix and only the current block, even after a short acceptance."""
    width = pattern.size(0)
    row = pos[:max(WINDOW, width)]
    mem = torch.where(row < count, cursor+row, capacity+row)
    start = cursor+count
    block = start+pos[:width]
    mask = (pos[None, :capacity] < start).expand(width, -1).clone()
    mask.index_copy_(1, block, pattern)
    return torch.cat((mem, block)), mask


def pattern_for(key, policy, device):
    if key == "dspine" and policy in (LINEAR | GRID_CHAIN | FRONTIER):
        size = (LINEAR | GRID_CHAIN | FRONTIER)[policy]+1
        return torch.ones((size, size), dtype=torch.bool, device=device).tril()
    if key == "dspine" and policy in WIDE_SPINE:
        size = WIDE_SPINE[policy].depth + 1
        return torch.ones((size, size), dtype=torch.bool, device=device).tril()
    if key == "dspine" and policy in MID_SPINE:
        return torch.ones((24, 24), dtype=torch.bool, device=device).tril()
    if key == "dspine" and policy in LONG_SPINE:
        return torch.ones((32, 32), dtype=torch.bool, device=device).tril()
    if (key, policy) in SETTINGS:
        policy = SETTINGS[key, policy].control
    if key == "dspark" and policy in ("graph-11-first7", "graph-open-11"):
        return visibility(11, "open" if policy == "graph-open-11" else "stair", device)
    if key == "dspark" and policy in TREE_SHAPES:
        return visibility(TREE_SHAPES[policy][2], "stair", device)
    if key in DEEP and policy in ("graph-7", "graph-11", "graph-15", "graph-open"):
        width = 15 if policy == "graph-open" else int(policy.split("-")[-1])
        return visibility(width, "open" if policy == "graph-open" else "stair", device)
    if key == "xpress" and policy in ("graph-512", "graph-full"):
        return torch.ones((16, 16), dtype=torch.bool, device=device)
    if key == "dflash-author" and policy == "graph-15":
        return torch.ones((16, 16), dtype=torch.bool, device=device)
    if key == "dspine" and (policy == "graph-15" or policy.removeprefix("graph-").removesuffix("-shared") in MODES
                            or policy in ("graph-tree-chain", "graph-tree-chain-shared")):
        return torch.ones((16, 16), dtype=torch.bool, device=device).tril()
    raise ValueError((key, policy))


class GraphDraft(ParallelDraft):
    """Share the model across policies. Give each policy private mutable storage."""
    def __init__(self, weights, key, policy, target, capacity=1536):
        long = LONG_SPINE.get(policy) if key == "dspine" else None
        middle = MID_SPINE.get(policy) if key == "dspine" else None
        wide = WIDE_SPINE.get(policy) if key == "dspine" else None
        scale = long or middle or wide or SETTINGS.get((key, policy))
        control = scale.control if scale is not None else policy
        if key in {"xpress", "dspine"}:
            model, self.refiner = weights
            if key == "dspine" and policy in FRONTIER:
                self.refiner = Proposal(self.refiner, "tree-best31-flex", four=True)
            elif key == "dspine" and policy in GRID_CHAIN:
                self.refiner = Proposal(self.refiner, "grid-chain")
            elif control.startswith("graph-tree-"):
                mode = control.removeprefix("graph-").removesuffix("-shared")
                self.refiner = Proposal(self.refiner, mode, depth=long.depth if long else None,
                                        nodes=wide.nodes if wide else None)
        else:
            model = weights
        if key == "dspark" and control in TREE_SHAPES:
            mode, width, _ = TREE_SHAPES[control]
            self.refiner = MarkovTree(mode, width)
        if scale is not None:
            self.refiner.divisor = scale.divisor
        sample = model.fc.weight
        self.key, self.capacity = key, capacity
        self.short = None
        self.pattern = pattern_for(key, policy, sample.device)
        super().__init__(model, control, self.pattern.size(0))
        # A round can commit every proposed token and one bonus token.
        self.window = max(WINDOW, self.width)
        if (model.training or any(getattr(layer, attr, None) is not None for layer in model.layers
                                  for attr in ("attention_conv", "mlp_conv"))
                or any(layer.self_attn.sliding_window is not None for layer in model.layers)
                or capacity < 2*self.window):
            raise ValueError("Only the released, full-attention draft layout is supported")
        self.embed = model.embed_tokens if key in DEEP else target.get_input_embeddings()
        if key not in DEEP:
            self.head = target.get_output_embeddings()
        config = model.config
        self.dim = config.head_dim
        self.pos = torch.arange(capacity+self.window, device=sample.device)
        self.rope = tuple(p[:, None] for p in model.rotary_emb(sample, self.pos[None]))
        shape = (1, config.num_key_value_heads, capacity+self.window, self.dim)
        self.bank = [(sample.new_zeros(shape), sample.new_zeros(shape)) for _ in model.layers]
        self.noise = self.pos.new_full((1, self.width), model.mask_token_id)
        self.features = sample.new_zeros((1, self.window, sample.size(1)))
        self.before = self.pos.new_zeros((1,))
        self.previous = self.pos.new_zeros((1,))
        self.count = self.pos.new_zeros((1,))
        self.graph = None

    def projection(self, a, data, where, cos, sin, i):
        k = a.k_proj(data).view(1, data.size(1), -1, self.dim)
        v = a.v_proj(data).view_as(k).transpose(1, 2)
        key, value = self.bank[i]
        key.index_copy_(2, where, rotate(a.k_norm(k).transpose(1, 2), cos, sin))
        value.index_copy_(2, where, v)
        return key[:, :, :self.capacity], value[:, :, :self.capacity]

    def prime(self, context):
        """A context row has no dependence on any proposal, at any layer."""
        n = context.size(1)
        if not 0 < n < self.capacity:
            raise ValueError("Invalid context length")
        memory = self.model.hidden_norm(self.model.fc(context))
        cos, sin = (p[:, :, :n] for p in self.rope)
        for i, layer in enumerate(self.model.layers):
            self.projection(layer.self_attn, memory, self.pos[:n], cos, sin, i)

    def hidden(self):
        """Compute private draft states before the output projection."""
        m, width, stash = self.model, self.width, None
        where, visible = layout(self.pos, self.previous, self.count, self.capacity, self.pattern)
        cos, sin = (p.index_select(2, where) for p in self.rope)
        memory = m.hidden_norm(m.fc(self.features))
        x = self.embed(self.noise)
        for i, layer in enumerate(m.layers):
            a = layer.self_attn
            z = layer.input_layernorm(x)
            q = a.q_proj(z).view(1, width, -1, self.dim)
            q = rotate(a.q_norm(q).transpose(1, 2), cos[:, :, -width:], sin[:, :, -width:])
            context = torch.cat([memory, z], 1)
            k, v = self.projection(a, context, where, cos, sin, i)
            h = attention(q, k, v, visible).view(1, width, -1)
            x = x + a.o_proj(h)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
            if self.key == "dspine":
                x, stash = self.refiner.write_layer(x, self.noise, i)
        return m.norm(x), stash

    def forward(self):
        m = self.model
        h, stash = self.hidden()
        if self.short is not None:
            if self.key == "dspark":
                tree = self.refiner if self.policy in TREE_SHAPES else None
                return self.short.dspark(h, self.noise[:, 0], tree)
            return self.short.dspine(h[0, 1:], stash, self.noise, self.refiner)
        if self.key in DEEP:
            base = m.compute_logits(h)
            if self.policy in TREE_SHAPES:
                return self.refiner.select(m.markov_head, base, self.noise[:, 0])
            return decode_head(m, base, self.noise[:, 0])
        if self.key == "dspine":
            return self.refiner.select(self.head(h[:, 1:])[0], stash, self.noise)
        if self.key == "xpress":
            return self.refiner.jacobi_refine_greedy(
                base_logits_full=self.head(h), h_full=h, anchor_ids=self.noise[:, 0],
                tok_am1_ids=self.before, num_passes=6,
                candidate_topc=512 if self.policy == "graph-512" else 0)
        return m.compute_logits(h[:, 1:], self.head).argmax(-1)

    @torch.inference_mode()
    def capture(self):
        if not self.pos.is_cuda or self.graph is not None:
            raise RuntimeError("Expect a single CUDA graph capture")
        worker = torch.cuda.Stream()
        worker.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(worker):
            self.count.fill_(self.window)
            for _ in range(2):
                self.forward()
            worker.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=worker):
                self.output = self.forward()
        torch.cuda.current_stream().wait_stream(worker)

    def begin(self, tokens, output, positions, prefix_size):
        if not 1 <= prefix_size <= self.capacity-self.width:
            raise ValueError("Prompt length incompatible with draft capacity")
        self.slices = []
        if self.short is not None:
            self.short.reset(output.logits)
        self.collect(output, prefix_size)
        self.cursor = max(0, prefix_size-self.window)
        if self.cursor:
            if self.slices[0].size(1) != prefix_size:
                raise ValueError("Missing prefill features")
            self.prime(self.slices[0][:, :self.cursor])
            self.slices[0] = self.slices[0][:, self.cursor:]

    def stage(self, tokens, start):
        """Load the new prefix and anchor without advancing the draft cursor."""
        current, = self.slices
        n = current.size(1)
        if not 1 <= n <= self.window or start != self.cursor+n or start+self.width > self.capacity:
            raise ValueError("Invalid graph draft context")
        self.slices.clear()
        self.features[:, :n].copy_(current)
        self.previous.fill_(self.cursor)
        self.count.fill_(n)
        self.noise[:, 0].copy_(tokens[:, start])
        if self.short is not None:
            self.short.prefix(tokens, start)
        if self.key == "xpress":
            self.before.copy_(tokens[:, start-1])

    def propose(self, tokens, start):
        self.stage(tokens, start)
        if self.graph is None:
            ids = self.forward()
        else:
            self.graph.replay()
            ids = self.output
        self.cursor = start
        if self.key == "dspark" and self.policy == "graph-11-first7":
            # Pay for all eleven predictions. Give the verifier only the first seven.
            ids = ids[:, :7]
        return Block(ids, None), False

    def update(self, output, block, proposal, target_ids, n, committed):
        if self.short is not None:
            self.short.accept(output.logits[0, :n], output.logits[0, n:])
        self.collect(output, n)


class GraphTree(GraphDraft):
    generate_tree = TreeDraft.generate_tree


def prepare(weights, key, policies, target, *, capture=True):
    graphs = {}
    for p in policies:
        if not p.startswith("graph-"):
            continue
        if key.startswith("compact"):
            from .compact_graph import CapturedCompact, CapturedTree
            cls = CapturedTree if p in MTP_TREES else CapturedCompact
            g = cls(weights, target, p)
        else:
            cls = GraphTree if p.startswith("graph-tree-") else GraphDraft
            if "vocab-" in p:
                from .narrow import Readout, SINGLE_IDS, projection
                control, cap, rule = projection(key, p)
                g = cls(weights, key, control, target, target.capacity)
                head = g.model.lm_head if key == "dspark" else g.head
                markov = g.model.markov_head if key == "dspark" else None
                g.short = Readout(head.weight, target.vocabulary_order, cap, rule, markov)
                if rule in SINGLE_IDS:
                    g.save_discarded = g.short.save_discarded
            else:
                g = cls(weights, key, p, target, target.capacity)
        if capture:
            g.capture()
        graphs[p] = g
    return graphs
