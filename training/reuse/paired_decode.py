"""Run the same two requests with separate or joint Qwen matrix products."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .adaptive_depth import SHORT, LONG
from .fork import Packed
from .transfer_probe import DEEP
from .tree import accepted_view, audit_tree, contiguous_pair, copy_segments, follow

WIDE = "graph-tree-best63-d31-flex-shared"
POLICIES = {"serial": None, "chain": "graph-15", "depth15": SHORT, "depth23": LONG,
            "depth31": DEEP, "clipped": WIDE, "expand": WIDE}
# A 63-node tree can still advance by at most 31 matches and a Qwen token.
MAX_MATCHES = {"serial": 0, "chain": 15, "depth15": 15, "depth23": 23,
               "depth31": 31, "clipped": 31, "expand": 31}


@dataclass
class Request:
    owner: int
    cache: object
    draft: object
    buffer: torch.Tensor
    answer: list
    steps: list

    def active(self, cap, eos):
        return len(self.answer) < cap and self.answer[-1] not in eos


def start(engine, owner, prompt, draft, cap, eos, *, first=None):
    n = prompt.size(1)
    bank = engine.banks[owner]
    if (prompt.shape != (1, n) or n < 1 or cap < 1 or n+cap+63 > engine.capacity
            or prompt.dtype != torch.long or prompt.device != bank.all_pos.device):
        raise ValueError("Reserve enough room for a full verification at the final start")
    cache = bank.make_cache()
    pos = bank.all_pos[None]
    y = bank(prompt, pos[:, :n], cache, True, True, logits_to_keep=1)
    tokens = prompt.new_empty((1, n+cap))
    tokens[:, :n] = prompt
    tokens[:, n] = y.logits[:, -1].argmax(-1)
    r = Request(owner, cache, draft, tokens, [int(tokens[0, n])], [])
    if first is not None:
        first(owner)
    if draft is not None and r.active(cap, eos):
        draft.begin(tokens, y, pos, n)
    return r


def cut(tree, n):
    """Best-first search selects the same first n nodes at either stopping point."""
    if not 1 <= n <= tree.parent.size(1):
        raise ValueError("Invalid prefix of a proposal tree")
    return Packed(tree.lane[:, :n], tree.depth[:, :n], tree.visible[:, :n, :n], tree.parent[:, :n])


def proposal(engine, request, policy, active, keep=None, *, prepared=None):
    if prepared is not None and policy != "short_tree":
        raise ValueError("Only short DSpine trees can share the vocabulary projection")
    if keep is not None and (policy != "expand" or type(keep) is not int or keep not in (15, 31, 63)):
        raise ValueError("Only a full tree can supply a variable prefix")
    i = request.cache.get_seq_length()
    tokens = request.buffer
    draft = request.draft
    tree = None
    if policy == "serial":
        ids = tokens[:, i:i+1]
    else:
        if prepared is None:
            result, reused = draft.propose(tokens, i)
            guesses = result.ids
        else:
            guesses, tree = prepared
            if tree is None or guesses.shape != (1, 15) or tree.parent.shape != guesses.shape:
                raise ValueError("Missing or incomplete grouped proposal")
            reused = False
        if reused or draft.cursor != i:
            raise ValueError("Unexpected reuse or draft cursor")
        if policy == "chain":
            if guesses.size(1) != 15:
                raise ValueError("Expected the 15-position DSpine chain")
        else:
            if prepared is None:
                tree = draft.refiner.tree
            wide = policy in ("clipped", "expand")
            expected = 63 if wide else 15 if policy == "short_tree" else 31
            if guesses.size(1) != expected:
                raise ValueError("Unexpected number of proposed paths")
            if keep is None and wide and (policy == "clipped" or active == 2):
                keep = 31
            if keep is not None and keep < expected:
                guesses, tree = guesses[:, :keep], cut(tree, keep)
        ids = torch.cat((tokens[:, i:i+1], guesses), 1)
    parents = tree.parent if tree is not None else engine.banks[request.owner].all_pos[:ids.size(1)-1][None]
    return engine.block(request.owner, ids, i, tree), parents


def advance(bank, request, top, output, evidence, cap, eos, audit):
    k = top.size(1)-1
    if len(evidence) != 3*k+1:
        raise ValueError("Incomplete verifier trace")
    guesses, parents, result = evidence[:k], evidence[k:2*k], evidence[2*k:]
    rows, hits, added = follow(guesses, parents, result, eos, cap-len(request.answer))
    n = len(rows)
    request.answer.extend(added)
    request.steps.append([k, hits, n, 0] + ([guesses, result, parents] if audit else []))
    if not request.active(cap, eos):
        return
    cursor = request.cache
    begin = cursor.get_seq_length()
    pieces = contiguous_pair(rows)
    if pieces is None:
        indices = top.new_tensor(rows)
        bank.commit(cursor, indices)

        def take(x):
            return x.index_select(1, indices)
    else:
        copy_segments(bank.storage, begin, pieces)
        cursor.size += n

        def take(x):
            return accepted_view(x, pieces)

    request.buffer[:, begin+1:begin+1+n] = take(top)
    draft = request.draft
    if hasattr(draft, "append_raw"):
        c = draft.model.c
        draft.append_raw([take(output.hidden_states[j+1])[0, -c.window:] for j in c.taps], n)
    elif draft is not None:
        states = [take(output.hidden_states[j+1]) for j in draft.model.target_layer_ids]
        draft.slices.append(torch.cat(states, dim=-1))


def verify_round(engine, active, policy, cap, eos, joint, audit, finished, *, limits=None, group=None):
    """Verify each active request exactly once. Call the host once for all decisions."""
    if limits is None:
        limits = [None]*len(active)
    if group is not None and policy != "short_tree":
        raise ValueError("Unexpected grouped projection")
    proposed = group(active) if group is not None else [None]*len(active)
    items = [proposal(engine, r, policy, len(active), k, prepared=p)
             for r, k, p in zip(active, limits, proposed, strict=True)]
    return verify_blocks(engine, active, items, cap, eos, joint, audit, finished)


def verify_blocks(engine, active, items, cap, eos, joint, audit, finished, *, observe=None):
    """Share one target call and one host synchronization over the active requests."""
    blocks = [b for b, _ in items]
    if joint:
        outputs = engine.verify(blocks)
        calls = 1
    else:
        outputs = [engine.verify([b])[0] for b in blocks]
        calls = len(blocks)
    tops = [o.logits.argmax(-1) for o in outputs]
    # Synchronize once for the group, including in the separate control.
    pieces = [torch.cat((b.tokens[:, 1:], parents, best), 1)[0]
              for (b, parents), best in zip(items, tops, strict=True)]
    packed = torch.cat(pieces)
    if observe is not None:
        observe("verifier", len(active))
    evidence = packed.tolist()
    if observe is not None:
        observe("readback", len(active))
    begin = 0
    for r, top, out, part in zip(active, tops, outputs, pieces, strict=True):
        end = begin+part.numel()
        advance(engine.banks[r.owner], r, top, out, evidence[begin:end], cap, eos, audit)
        if finished is not None and not r.active(cap, eos):
            finished(r.owner)
        begin = end
    return calls


@torch.inference_mode()
def generate(engine, prompts, drafts, policy, cap, eos, *, joint, audit=False, finished=None):
    """The controls use identical prefill, draft, host decisions and cache commits."""
    if (len(prompts) != 2 or len(drafts) != 2 or policy not in POLICIES
            or (policy == "serial" and any(d is not None for d in drafts))
            or (policy != "serial" and (drafts[0] is drafts[1] or any(d is None for d in drafts)))):
        raise ValueError("Supply two prompts and two independent draft states")
    pair = []
    for i, prompt in enumerate(prompts):
        request = start(engine, i, prompt, drafts[i], cap, eos)
        pair.append(request)
        if finished is not None and not request.active(cap, eos):
            finished(i)
    calls = 0
    while active := [r for r in pair if r.active(cap, eos)]:
        calls += verify_round(engine, active, policy, cap, eos, joint, audit, finished)
    if audit:
        for r in pair:
            audit_tree(r.steps, r.answer, eos, cap)
    lengths = [len(r.steps) for r in pair]
    if calls != (max(lengths) if joint else sum(lengths)):
        raise ValueError("Verifier call accounting failure")
    return [(r.answer, r.steps) for r in pair], calls
