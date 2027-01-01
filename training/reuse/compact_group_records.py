"""Audit Compact trees and charge each timed group once when scoring correct answers."""
from __future__ import annotations

from ..candidate_retention import sha_file
from . import golem_records, golem_study
from .compact import Config
from .math_panel import CAP, grade, verified
from .native_panel import question_block
from .packet_cost import contrasts, grouped, summarize
from .packet_system import COMPACT, SERIAL, TREE

BASE = COMPACT+"/"+TREE
GROUPED = BASE+"-grouped-head"
METHODS = {SERIAL: (1, False), BASE: (32, True), GROUPED: (32, True)}
PAIRS = [(SERIAL, BASE), (SERIAL, GROUPED), (BASE, GROUPED)]


def _check_slots(audits):
    """Each depth draws from one 16-token shortlist, including branches Qwen skips."""
    for row in audits:
        if row["method"] == SERIAL:
            continue
        for path in row["events"]:
            for _, _, _, _, guesses, _, parents in path:
                depths = [0]
                tokens = [set() for _ in range(Config.slots)]
                for token, parent in zip(guesses, parents, strict=True):
                    # The shared Golem audit checks that every parent precedes its child.
                    slot = depths[parent]
                    if slot >= Config.slots:
                        raise ValueError("Compact tree exceeds seven slots")
                    tokens[slot].add(token)
                    if len(tokens[slot]) > 16:
                        raise ValueError("Compact slot exceeds its 16-token shortlist")
                    depths.append(slot+1)


def reconcile(data, rows, audits, grader):
    """Allow grouped trees to change at load four while preserving every Qwen token."""
    count = data["count"]
    labels = range(4) if count == 4 else range(8, 32)
    if count not in (4, 24) or data["labels"] != list(map(str, labels)):
        raise ValueError("Expected the pilot quartet or the six development quartets")
    stats = golem_records.verify(data, rows, audits, SERIAL, BASE, GROUPED)
    _check_slots(audits)
    for sample in stats["measured"]:
        # The base projection scores seven slots before search selects 31 nodes.
        method = sample["method"]
        slots = 0 if method == SERIAL else Config.slots
        # A grouped step projects all live slots together, even for the final singleton.
        sample["draft_head_calls"] = {SERIAL: 0, BASE: sample["request_steps"], GROUPED: sample["calls"]}[method]
        sample["draft_scores"] = sample["request_steps"]*slots*Config.vocab
    cells = grouped(data, rows, data["methods"], grader)
    return dict(stats=stats, components=golem_study.components(audits),
                totals=summarize(data, cells, data["methods"], SERIAL),
                comparisons=contrasts(cells, count, SERIAL, PAIRS))


def score(args, data, rows):
    """Recover private labels from the verified panel after all timing has finished."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(data["paths"]["target"], local_files_only=True, trust_remote_code=False)
    items = question_block(verified(args.root, tok, args.study), data["count"])
    if (data["cap"] != CAP or data["inputs"] != [item.ids for item in items]
            or data["labels"] != [str(item.index) for item in items]):
        raise ValueError("Measured prompts or response cap differ from the private panel")

    def grader(i, ids):
        return grade(tok, ids, data["eos"], items[i].gold, data["cap"])

    path = args.out/"paths.jsonl"
    result = reconcile(data, rows, golem_study.read_rows(path), grader)
    return dict(paths=sha_file(path), **result)
