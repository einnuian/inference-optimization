"""Separate Compact development diagnostics by conversation family and context length."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from pathlib import Path

from ..candidate_retention import sha_file
from ..native_export_contract import TARGET
from ..regenerated_rows import RegeneratedRows
from .artifacts import digest, read
from .diagnostic import groups
from .h100_candidate import VALIDATION
from .supervision import validation_cut
from .validation_sample import EXPECTED_INPUTS, EXPECTED_ROWS, choose

BRANCH = "e22c885836a46dce42d6c25f028e9d7ad3d04b6a729578189d5ecf077a8a6f44"
STATES = "24dbb94df5cac7432f5eb5e31702ce8fc3a11b1c9d45c33fc3b5c84cd6de53ce"
CHAT = "mlabonne/ultrachat_200k_sft"
LIMITS = (512, 2048, 4096, 8192)
WIDTH = 7
IDENTITY = "22ab17b85c214b68b46191c784c52f5f676a18faf550570547acbe03100585b7"


def earlier(rows, branch, states):
    """Reconstruct five overlapping development panels from their original receipts."""
    branch, states = Path(branch), Path(states)
    if (sha_file(branch / "panel.json") != BRANCH or sha_file(states / "inputs.json") != STATES
            or sha_file(branch / "members.json") != read(branch / "panel.json")["members"]):
        raise ValueError("Changed earlier validation memberships")
    old = [i for _, i in groups(rows)]
    selected = choose(rows, old, set())
    if (digest(selected) != EXPECTED_ROWS
            or digest([rows[o["index"]]["prompt_ids"] for o in selected]) != EXPECTED_INPUTS):
        raise ValueError("The earlier 64-prompt sample differs")
    confirm = read(branch / "members.json")
    greedy = [r for r in read(states / "inputs.json")["rows"] if r["split"] == "validation"]
    other = (selected, confirm, greedy)
    for recs in other:
        for r in recs:
            row = rows[r["index"]]
            if (r["group"], r["conversation"], r["prompt"]) != (
                    digest(row["group_id"]), digest(row["conversation_id"]), digest(row["prompt_ids"])):
                raise ValueError("Different prior conversation or prompt")
    panels = [old[:128], old[128:]] + [[r["index"] for r in recs] for recs in other]
    prior = set().union(*panels)
    if (list(map(len, panels)) != [128, 256, 64, 256, 128] or len(prior) != 704
            or len({rows[i]["group_id"] for i in prior}) != 695):
        raise ValueError("Unexpected prior panel sizes")
    return prior


def cases(rows, prior):
    """Keep all unused eligible turns. Later inference clusters turns by family."""
    families = {rows[i]["group_id"] for i in prior}
    conversations = {rows[i]["conversation_id"] for i in prior}
    blocked = {digest(rows[i]["prompt_ids"]) for i in prior}
    for i, row in enumerate(rows):
        prompt = row["prompt_ids"]
        if (row["group_id"] in families or row["conversation_id"] in conversations
                or digest(prompt) in blocked):
            continue
        cut, = validation_cut(row, i)
        reply = row["completion_ids"]
        if not 0 <= cut < len(reply):
            raise ValueError("Invalid validation cut")
        # Set the horizon before looking at either model. Keep early target stops.
        if len(reply) - cut < WIDTH:
            continue
        prefix = prompt + reply[:cut]
        if not 2 <= len(prefix) <= LIMITS[-1]:
            raise ValueError("Invalid confirmed history")
        yield dict(index=i, family=digest(row["group_id"]), source=row["source"],
                   size=len(prefix), bucket=next(n for n in LIMITS if len(prefix) <= n),
                   cut=cut, prefix=digest(prefix)), prefix


def inventory(items):
    def count(bucket):
        part = [row for row in items if row["bucket"] == bucket]
        return dict(turns=len(part), families=len({r["family"] for r in part}),
                    sources=dict(Counter(r["source"] for r in part)))
    return dict(turns=len(items), families=len({r["family"] for r in items}),
                prefixes=len({r["prefix"] for r in items}), identity=digest(items),
                buckets={str(b): count(b) for b in LIMITS})


def panel(root, branch, states):
    path = root / "data/local-round1/validation-selection.jsonl"
    with closing(RegeneratedRows(path, split="validation_selection", revision=TARGET)) as val:
        if val.sha256 != VALIDATION or len(val) != 2098:
            raise ValueError("Wrong development corpus")
        rows = [val[i] for i in range(len(val))]
    prior = earlier(rows, branch, states)
    items = list(cases(rows, prior))
    report = inventory([r for r, _ in items])
    if (report["turns"] != report["prefixes"] or report["turns"] != 497
            or report["identity"] != IDENTITY or report["families"] != 328
            or [report["buckets"][str(k)]["families"] for k in LIMITS] != [236, 119, 43, 17]
            or report["buckets"]["8192"]["sources"] != {CHAT: 28}):
        raise ValueError("Unexpected development coverage")
    return items, report
