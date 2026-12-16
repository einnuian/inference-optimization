"""Greedy verification for one packed candidate tree and one physical KV bank.

Logical positions determine RoPE. Packed row indices determine storage. A
node can attend to its own path and the committed prefix. Only verified rows
are copied to the next prefix. A side branch never inherits a sibling's KV.
"""
from __future__ import annotations

import torch

from .fork import Packed, pack
from .rivals import RivalDraft
from .spine import transition_scores
from .static import StaticQwen


def follow(guesses, parent, top, eos, room):
    """Return selected target rows, accepted guesses and the emitted IDs."""
    if room < 1 or len(guesses) != len(parent) or len(top) != len(parent)+1:
        raise ValueError("Invalid tree width or room")
    children = {}
    for i, (p, token) in enumerate(zip(parent, guesses), 1):
        if not 0 <= p < i or (p, token) in children:
            raise ValueError("Tree orders parents before distinct children")
        children[p, token] = i
    chosen, accepted, ids, row = [], 0, [], 0
    while True:
        chosen.append(row)
        token = top[row]
        ids.append(token)
        row = children.get((row, token))
        accepted += int(row is not None)
        if row is None or len(ids) == room or token in eos:
            return chosen, accepted, ids


def audit_tree(events, ids, eos, cap):
    """Reconstruct the path independently by propagating reachability in row order."""
    result = ids[:1]
    for k, accepted, n, reused, guesses, top, parents in events:
        if (len(result) >= cap or result[-1] in eos or reused or k != len(guesses)
                or k != len(parents) or len(top) != k+1):
            raise AssertionError("Invalid tree audit shape or termination")
        path = [0]
        for i, (token, parent) in enumerate(zip(guesses, parents), 1):
            if parent == path[-1] and top[parent] == token:
                path.append(i)
        count = 0
        for i in path:
            result.append(top[i])
            count += 1
            if len(result) == cap or result[-1] in eos:
                break
        if count != n or min(len(path)-1, n) != accepted:
            raise AssertionError("Audit path differs from acceptance")
    if result != ids or (len(result) < cap and result[-1] not in eos):
        raise AssertionError("Visible response differs from tree audit")


def contiguous_pair(rows):
    """Return the two ranges for a simple path. A second gap requires a gather."""
    if not rows or rows[0] != 0:
        raise ValueError("Missing anchor")
    end = len(rows)
    first = next((i for i, j in enumerate(rows) if i != j), end)
    if first == end:
        return first, first, 0
    source = rows[first]
    if source < first or any(b <= a for a, b in zip(rows[first:], rows[first+1:])):
        raise ValueError("Expected increasing indices on a path")
    if rows[-1] != source+end-first-1:
        return None
    return first, source, end-first


def segments(rows):
    """The restricted path order guarantees at most one gap."""
    pieces = contiguous_pair(rows)
    if pieces is None:
        raise ValueError("Expected at most one gap in the accepted path")
    return pieces


def copy_segments(storage, start, pieces):
    """Leave the main prefix in place. Only a noncontiguous suffix moves."""
    first, src, tail = pieces
    if tail:
        x = storage[..., start+src:start+src+tail, :]
        if first+tail > src:
            x = x.clone()
        storage[..., start+first:start+first+tail, :].copy_(x)


def accepted_view(x, pieces):
    first, src, tail = pieces
    if not tail:
        return x[:, :first]
    return torch.cat([x[:, :first], x[:, src:src+tail]], dim=1)


class TreeQwen(StaticQwen):
    """Use the same Qwen weights and matrix arithmetic for chains and trees."""
    def __init__(self, target, capacity=1536, fixed=True, *, ordered=False):
        super().__init__(target, capacity, fixed, ordered=ordered)
        # Pack the original layout so compaction takes one gather across all layers.
        kv = self.bank[0][0]
        self.storage = kv.new_zeros((len(self.bank), 2, *kv.shape))
        self.bank = {i: tuple(row.unbind(0)) for i, row in enumerate(self.storage.unbind(0))}
        self.tree_graph = None
        self.routed_graphs = {}
        self.captured_options = None

    def tree_step(self, ids, physical, depth, ancestors, *, shared=False):
        # The first physical row stores the anchor. Its relative depth is zero.
        position = torch.nn.functional.pad(depth, (1, 0))[0] + physical[0]
        view = torch.nn.functional.pad(ancestors[0], (1, 0, 1, 0))
        view[:, 0] = True
        mask = (self.all_pos[None] < physical[0]).expand(ids.size(1), -1).clone()
        mask.index_copy_(1, physical, view)
        return self.step(ids, position, layout=(physical, mask), shared=shared)

    def routed_graph(self, nodes):
        return self.routed_graphs.get(nodes)

    @torch.inference_mode()
    def capture_tree(self, k=15, *, shared=False):
        current = self.routed_graph(k) if shared else self.tree_graph
        if (not self.all_pos.is_cuda or current is not None or k >= self.capacity
                or k not in ((7, 15, 31, 47, 63) if shared else (15,))
                or (shared and not self.ordered)
                or self.captured_options not in (None, (self.ordered, self.uniform_norm, self.uniform_silu))):
            raise ValueError("Expected a supported tree width with consistent verifier settings")
        worker = torch.cuda.Stream()
        worker.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(worker):
            ids = self.all_pos.new_zeros((1, k+1))
            physical = self.all_pos[:k+1].clone()
            depth = self.all_pos[1:k+1].clone()[None]
            visible = torch.ones((1, k, k), device=ids.device, dtype=torch.bool).tril()
            for _ in range(2):
                self.tree_step(ids, physical, depth, visible, shared=shared)
            worker.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=worker):
                out = self.tree_step(ids, physical, depth, visible, shared=shared)
            if shared:
                self.routed_graphs[k] = (graph, ids, physical, depth, visible, out)
            else:
                self.tree_graph = (graph, ids, physical, depth, visible, out)
            self.captured_options = self.ordered, self.uniform_norm, self.uniform_silu
        torch.cuda.current_stream().wait_stream(worker)

    def verify_tree(self, ids, tree, cache, *, shared=False):
        start = cache.get_seq_length()
        k = ids.size(1)
        if (start < 1 or start+k > self.capacity or not 1 < k <= 64 or ids.shape != (1, k)
                or tree.depth.shape != (1, k-1) or tree.visible.shape != (1, k-1, k-1)):
            raise ValueError("Invalid packed block geometry")
        physical = self.all_pos[start:start+k]
        graph_data = self.routed_graph(k-1) if shared else self.tree_graph
        if graph_data is None:
            if shared:
                raise ValueError("Missing shared-history graph")
            return self.tree_step(ids, physical, tree.depth, tree.visible)
        if self.captured_options != (self.ordered, self.uniform_norm, self.uniform_silu):
            raise ValueError("The verifier changed after tree capture")
        graph, dst, slots, depth, visible, out = graph_data
        if dst.shape != ids.shape:
            raise ValueError("The tree width differs from the recorded graph")
        dst.copy_(ids)
        slots.copy_(physical)
        depth.copy_(tree.depth)
        visible.copy_(tree.visible)
        graph.replay()
        return out

    def commit(self, cache, ordered):
        start = cache.get_seq_length()
        n = ordered.numel()
        # index_select materializes the source before the overlapping write.
        self.storage[..., start:start+n, :].copy_(self.storage.index_select(-2, ordered+start))
        cache.size += n


class Proposal:
    def __init__(self, bridge, mode, *, depth=None, nodes=None, four=False):
        if four and (mode != "tree-best31-flex" or depth is not None or nodes is not None):
            raise ValueError("Use four-parent search with the full score grid and 31 nodes")
        self.four = four
        if nodes is not None and (mode != "tree-best31-flex" or depth is not None or nodes not in (7, 15, 47, 63)):
            raise ValueError("Variable tree widths use the full DSpine pass and a dedicated verifier graph")
        if depth is not None and (mode != "tree-best31-flex" or depth not in (15, 23, 31)):
            raise ValueError("Expected a 31-node DSpine tree with a supported depth")
        self.depth, self.nodes = depth, nodes
        self.base = bridge
        self.write_layer = bridge.write_layer
        self.mode = mode
        self.divisor = 1.
        self.slot_scale = None
        self.tree = None

    def select(self, scores, stash, ids):
        b = self.base
        if self.mode == "tree-chain":
            result = b.select(scores, stash, ids)
            if self.tree is None:
                prev = torch.arange(result.size(1), device=result.device)[None]
                self.tree = Packed(torch.zeros_like(prev), prev+1, prev[:, None, :] <= prev[:, :, None], prev)
            return result
        if scores.is_cuda:
            cand = b.kernels.topk_ids(scores, 16)
        else:
            cand = scores.argsort(dim=-1, descending=True, stable=True)[:, :16].sort(-1).values
        return self.select_candidates(cand, stash, ids)

    def select_candidates(self, cand, stash, ids):
        b = self.base
        raw = transition_scores(stash, b.norm, cand, ids, b.head, b.tg, b.tsv, b.bias)
        scores = (raw-raw.amax(-1, keepdim=True))/stash[1][1:, None, None].clamp_min(1e-6)
        mode = self.mode.removesuffix("-flex")
        if mode == "grid-chain":
            # A single path from exactly the same FP32 conditional scores as
            # both search methods. The optimized chain uses Tencent's fused table.
            from .wide import prefix_maps
            self.last_grid = cand[None], scores[None]
            idx = scores.argmax(-1)
            if cand.is_cuda:
                out = ids.new_empty((1, len(cand)))
                b.kernels.serial_chain(idx, cand, out, len(cand)+1)
                return out
            return cand[None].gather(-1, prefix_maps(idx[None])).squeeze(-1)
        rows = 31 if mode in ("tree-best31", "tree-branch31-segments") else 15
        if mode in ("tree-best", "tree-best31"):
            from .best import search_tree
            self.last_grid = cand[None], scores[None]
            if self.depth is not None:
                if scores.shape != (31, 16, 16) or cand.shape != (31, 16):
                    raise ValueError("Depth controls need the entire 31-position proposal")
                scores = scores[:self.depth]
            ranking = scores if self.divisor == 1. else scores.float()/self.divisor
            if self.slot_scale is not None:
                if self.divisor != 1. or self.depth != 31 or self.slot_scale.shape != (31, 1, 1):
                    raise ValueError("Per-position scaling requires the unscaled 31-position tree")
                ranking = scores.float()*self.slot_scale
            self.tree = search_tree(ranking[None], self.nodes or rows, four=self.four)
        else:
            self.tree = pack(scores[None], rows=rows, **MODES[self.mode])
        if self.mode == "tree-repair":
            from .frontier import refine
            self.tree = refine(self.tree, scores[None])
        return self.tree.tokens(cand[None])


MODES = {"tree-unit": {}, "tree-half": {"temperature": .5},
         "tree-double": {"alternatives": 2}, "tree-seven": {"keep": 7},
         "tree-best-flex": {}, "tree-best31-flex": {},
         "tree-best31": {}, "tree-branch31-segments": {"alternatives": 2, "path_order": True},
         "tree-best": {}, "tree-packed": {"alternatives": 2, "path_order": True},
         "tree-repair": {}, "tree-unit-segments": {"path_order": True},
         "tree-double-segments": {"alternatives": 2, "path_order": True}}


class TreeDraft(RivalDraft):
    def __init__(self, parts, policy, target):
        if policy not in MODES and policy != "tree-chain":
            raise ValueError(policy)
        model, bridge = parts
        super().__init__((model, Proposal(bridge, policy)), "dspine", "fresh", target)
        self.policy = policy

    @torch.inference_mode()
    def generate_tree(self, target, prefix, cap, eos, *, audit=False):
        start = prefix.size(1)
        end = start+cap
        positions = torch.arange(end+16, device=prefix.device)[None]
        tokens = prefix.new_empty((1, end+16))
        tokens[:, :start] = prefix
        cursor = target.make_cache()
        y = target(prefix, positions[:, :start], cursor, True, True, logits_to_keep=1)
        tokens[:, start] = y.logits[:, -1].argmax(-1)
        ids, rounds = [int(tokens[0, start])], []
        if cap == 1 or ids[0] in eos:
            return ids, rounds
        self.begin(tokens, y, positions, start)
        del y
        rewrite = getattr(self, "rewrite_tree", None)
        while start+1 < end:
            if start != cursor.get_seq_length():
                raise RuntimeError("Verifier and draft history differ")
            block, _ = self.propose(tokens, start)
            tree = self.refiner.tree
            candidates = block.ids
            if rewrite is not None:
                candidates, tree = rewrite(tokens[0, :start+1], candidates, tree)
            submitted = torch.cat((tokens[:, start:start+1], candidates), 1)
            ordered = self.policy.endswith("-segments")
            shared = ordered or self.policy.endswith("-shared")
            out = target.verify_tree(submitted, tree, cursor, shared=shared)
            best = out.logits.argmax(-1)
            k = candidates.size(1)
            trace = torch.cat([candidates, tree.parent, best], 1)[0].tolist()
            guesses, parents, top = trace[:k], trace[k:2*k], trace[2*k:]
            chosen, hits, committed = follow(guesses, parents, top, eos, end-start-1)
            n = len(chosen)
            ids.extend(committed)
            rounds.append([k, hits, n, 0] + ([guesses, top, parents] if audit else []))
            if ids[-1] in eos or start+n+1 == end:
                break
            pieces = segments(chosen) if ordered else None
            if self.policy.endswith("-flex-shared"):
                # Search can take any number of turns. Only the realized path matters.
                pieces = contiguous_pair(chosen)
            if pieces is not None:
                tokens[:, start+1:start+1+n] = accepted_view(best, pieces)
                copy_segments(target.storage, start, pieces)
                cursor.size += n
                def take(x):
                    return accepted_view(x, pieces)
            else:
                order = tokens.new_tensor(chosen)
                tokens[:, start+1:start+1+n] = best.index_select(1, order)
                target.commit(cursor, order)
                def take(x):
                    return x.index_select(1, order)
            if getattr(self, "short", None) is not None and self.short.mode == "verified":
                self.short.accept(take(out.logits)[0])
            if hasattr(self, "collect_path"):
                self.collect_path(out, n, take)
            elif hasattr(self, "append_raw"):
                self.append_raw([take(out.hidden_states[j+1])[0, -self.model.c.window:] for j in self.model.c.taps], n)
            else:
                history = [take(out.hidden_states[j+1]) for j in self.model.target_layer_ids]
                self.slices.append(torch.cat(history, dim=-1))
            start += n
        return ids, rounds
