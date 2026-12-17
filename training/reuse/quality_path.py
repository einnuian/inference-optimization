"""Audit the realized DSpine path, every final sibling and the stored Qwen states."""
from __future__ import annotations

import torch

from .history_benchmark import explicit
from .quality_cases import describe
from .tree import accepted_view, contiguous_pair, copy_segments


def forced_path(history, proposals, parents):
    """A supplied token selects an existing child or starts the next round."""
    children = {}
    for i, (p, t) in enumerate(zip(parents, proposals, strict=True), 1):
        if not 0 <= p < i or (p, t) in children:
            raise ValueError("Invalid path")
        children[p, t] = i
    keep = [0]
    for token in history:
        row = children.get((keep[-1], token))
        if row is None:
            break
        keep.append(row)
    return keep


def commit(target, cursor, rows, out, draft):
    """Use the same two copy paths as the measured decoder."""
    pieces = contiguous_pair(rows)
    if pieces is None:
        ids = target.all_pos.new_tensor(rows)
        target.commit(cursor, ids)
        def take(x):
            return x.index_select(1, ids)
    else:
        copy_segments(target.storage, cursor.size, pieces)
        cursor.size += len(rows)
        def take(x):
            return accepted_view(x, pieces)
    draft.slices.append(torch.cat([take(out.hidden_states[j+1]) for j in draft.model.target_layer_ids], -1))


def check_final(target, cursor, submitted, tree, paths, rows, original):
    """Test every node against a separate causally masked linear sequence.

    Reuse the committed prefix. Every call overwrites its own tentative tail.
    Perturb all off-path tokens and require identical scores on the path.
    """
    start = cursor.size
    altered = submitted.clone()
    changed = torch.ones_like(altered, dtype=torch.bool)
    changed[:, rows] = False
    altered[changed] = (altered[changed]+1) % original.size(-1)
    other = target.verify_tree(altered, tree, cursor, shared=True)
    stable = torch.equal(other.logits[0, rows], original[rows])
    exact = 0
    positions = target.all_pos[None, start:start+32]
    base = int(submitted[0, 0])
    for j, path in enumerate(((), *paths)):
        linear = submitted.new_zeros((1, 32))
        linear[0, :1+len(path)] = submitted.new_tensor((base, *path))
        fresh = target.make_cache()
        fresh.size = start
        answer = target(linear, positions, fresh, True, False)
        exact += int(torch.equal(answer.logits[0, len(path)], original[j]))
    return dict(unchanged_after_sibling_edit=stable, linear_rows_equal=exact, rows=len(paths)+1,
                altered_tokens=int(changed.sum()))


def prefill(target, tokens, n):
    cache = target.make_cache()
    y = target(tokens[:, :n], target.all_pos[None, :n], cache, True, True, logits_to_keep=1)
    return cache, y


def controlled_prefix(target, draft, prompt, history):
    n = len(prompt)
    end = n + len(history)
    if not history or not n or end+32 > target.capacity:
        raise ValueError("Missing prompt, generated prefix or room for verification")
    tokens = target.all_pos.new_tensor([prompt+history])
    pos = target.all_pos[None]
    cursor, first = prefill(target, tokens, n)
    winners = [int(first.logits[0, -1].argmax())]
    linear = []
    for start in range(n, end):
        out = target(tokens[:, start:start+1], pos[:, start:start+1], cursor, True, True)
        linear.append(out.logits[0, 0].clone())
    linear = torch.stack(linear)
    winners.extend(linear[:-1].argmax(-1).tolist())
    state = target.storage[..., :end, :].clone()
    cursor, y = prefill(target, tokens, n)
    draft.begin(tokens, y, pos, n)
    equal_logits = equal_kv = turns = 0
    while cursor.size < end:
        start = cursor.size
        block, _ = draft.propose(tokens, start)
        tree = draft.refiner.tree
        submitted = torch.cat((tokens[:, start:start+1], block.ids), 1)
        out = target.verify_tree(submitted, tree, cursor, shared=True)
        selected = forced_path(history[start-n+1:], block.ids[0].tolist(), tree.parent[0].tolist())
        stop = start+len(selected)
        if stop > end:
            raise ValueError("Passed the supplied prefix")
        realized = out.logits[0, selected]
        equal_logits += int((realized == linear[start-n:stop-n]).all(-1).sum())
        turns += 1
        if stop == end:
            original = out.logits[0].clone()
            paths = explicit(block.ids, tree)
            final_scores = describe(realized[-1])
        commit(target, cursor, selected, out, draft)
        equal_kv += int((target.storage[..., start:stop, :] == state[..., start:stop, :])
                        .movedim(-2, 0).reshape(len(selected), -1).all(-1).sum())
        if stop == end:
            probe = target.make_cache()
            probe.size = start
            last = check_final(target, probe, submitted, tree, paths, selected, original)
    return dict(serial=describe(linear[-1]), tree=final_scores, length=len(history), rounds=turns,
                logits_equal=equal_logits, cache_equal=equal_kv, natural=winners == history,
                **last)


def transformers_prefix(net, prompt, history):
    """Cross fresh full-context and single-token cached evaluation in Transformers."""
    from transformers import DynamicCache
    x = net.get_input_embeddings().weight.new_tensor([prompt+history], dtype=torch.long)
    full = net(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1]
    cache = DynamicCache()
    out = net(input_ids=x[:, :len(prompt)], past_key_values=cache, use_cache=True, logits_to_keep=1)
    winners = []
    for at in range(len(prompt), x.size(1)):
        winners.append(out.logits[0, -1].argmax())
        out = net(input_ids=x[:, at:at+1], past_key_values=cache, use_cache=True, logits_to_keep=1)
    if cache.get_seq_length() != x.size(1):
        raise ValueError("Transformers did not consume the frozen history")
    step = out.logits[0, -1]
    return dict(fresh=describe(full), cached=describe(step), natural=torch.stack(winners).tolist() == history,
                max_abs_logit_change=float((step.float()-full.float()).abs().max()))


def exact(record):
    return (record["logits_equal"] == record["cache_equal"] == record["length"]
            and record["rows"] == record["linear_rows_equal"] == 32
            and record["unchanged_after_sibling_edit"] and record["serial"] == record["tree"])
