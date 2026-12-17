"""Compare history proposals at a fixed number of verified token paths.

The search reads the prompt, committed tokens and proposed nodes only.
The scorer reads the teacher continuation after the tree is complete.
"""
from __future__ import annotations

from .best import reference


def suffix(history, *, after=(), limit=8, count=4):
    """Query with a proposed prefix. Copy only from the committed history."""
    if not history or min(limit, count) < 1:
        raise ValueError("Require a committed anchor and positive lengths")
    query = (*history[-limit:], *after)[-limit:]
    for n in range(min(len(query), len(history)-1), 0, -1):
        key = query[-n:]
        for i in range(len(history)-1, n-1, -1):
            if history[i-n:i] == key:
                return n, history[i:i+count]
    return 0, ()


def paths(grid, width, divisor=1.):
    """Recover the ranked token histories, retaining distinct ancestors."""
    if len(grid.scores) != 1 or divisor <= 0:
        raise ValueError("Expected a single tree and a positive scale")
    tree = reference((grid.scores.float()/divisor).log_softmax(-1), width)
    nodes = [()]
    for parent, token in zip(tree.parent[0].tolist(), tree.tokens(grid.candidates)[0].tolist()):
        nodes.append(nodes[parent]+(token,))
    return tuple(nodes[1:])


def allocate(original, path, depth=7):
    """Keep one path, then fill every remaining position in best-first order."""
    if len(path) > min(depth, len(original)):
        raise ValueError("Proposed path exceeds capacity")
    seen = {()}
    for node in original:
        if node in seen or node[:-1] not in seen or len(node) > depth:
            raise ValueError("Expect distinct paths with parents first")
        seen.add(node)
    if not path or path in seen:
        return original
    ordered = dict.fromkeys(path[:n] for n in range(1, len(path)+1))
    ordered.update(dict.fromkeys(original))
    return tuple(ordered)[:len(original)]


def alternatives(original, history, depth=7):
    """Vary the matched suffix, continuation length and location of the copy."""
    history = tuple(history)
    _, one = suffix(history, limit=1)
    n, seq = suffix(history)
    # A proposed node may expose a longer match. Use its predicted tokens
    # only to form the query and keep its ancestors in the same tree.
    key, candidate = (n, 0), seq
    for node in original[:4]:
        if len(node) >= depth:
            continue
        match, tail = suffix(history, after=node, count=min(4, depth-len(node)))
        if match >= 2 and (match, -len(node)) > key:
            key, candidate = (match, -len(node)), node+tail
    return {"original": original, "next": allocate(original, seq[:1], depth),
            "unigram": allocate(original, one, depth),
            "suffix": allocate(original, seq, depth),
            "phrase": allocate(original, seq if n >= 2 else (), depth),
            "branch": allocate(original, candidate, depth)}


def frontier(original, history, depth, *, extra=4):
    """Extend a deep prediction only when its final phrase occurred in committed text.

    Each eligible node has already reached the drafter's last position.
    A selected continuation displaces at most four lower-ranked nodes. The
    resulting path can extend past the final position of the neural draft.
    """
    if not 1 <= depth < len(original) or not 1 <= extra <= 4:
        raise ValueError("Expected room for copied descendants")
    history = tuple(history)
    if not history:
        raise ValueError("Expected committed tokens")
    key, path = 0, ()
    for node in original:
        if len(node) != depth:
            continue
        n, tail = suffix(history, after=node, count=min(extra, len(original)-depth))
        if n >= 3 and n > key:
            key, path = n, node+tail
    return allocate(original, path, depth+extra)


def accepted(nodes, truth):
    target = tuple(truth)
    return max((len(v) for v in nodes if target[:len(v)] == v), default=0)
