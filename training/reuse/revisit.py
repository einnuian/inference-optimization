"""Separate repeated data from repeated prediction windows at equal supervision."""
from __future__ import annotations

from dataclasses import dataclass
import random

from ..refresh_warmup import sample_cuts
from .artifacts import digest

TURNS, PASSES, CAP, SLOTS = 2048, 9, 64, 7
RULES = ("fixed", "redraw", "cycle")
STARTS, LABELS = 129260, 897637
ORIGINAL = "ce679bf6e07fcb29e13e11d0150c41dc7aad4500c1753d5eae07e7fd124c2904"


def positions(length, rank, visit, rule, seed=42):
    """Keep every partial end window in its original place and vary whole windows only."""
    if (rule not in RULES or not 0 <= visit < PASSES or not 0 <= rank < TURNS
            or length < 1):
        raise ValueError("Expected a registered turn, visit and sampling rule")
    # sample_cuts uses a single permutation. Its prefix agrees at every cap.
    permutation = sample_cuts(length, length, seed, rank)
    original = permutation[:CAP]
    if not visit or rule == "fixed" or length <= CAP:
        return original
    full = length - SLOTS + 1
    count = sum(i < full for i in original)
    if rule == "redraw":
        replacements = iter(sample_cuts(full, count, f"{seed}/visit/{visit}", rank))
    else:
        pool = [i for i in permutation if i < full]
        offset = visit * count
        replacements = (pool[(offset+j) % full] for j in range(count))
    return [next(replacements) if i < full else i for i in original]


@dataclass(frozen=True)
class Schedule:
    order: tuple
    ranks: tuple
    rule: str
    seed: int

    def cuts(self, cursor, length):
        if not 0 <= cursor < len(self.order):
            raise ValueError("Training cursor outside the registered visits")
        return positions(length, self.ranks[cursor], cursor//TURNS, self.rule, self.seed)

    def signature(self):
        return dict(rule=self.rule, passes=PASSES, turns=TURNS, slots=SLOTS,
                    first_pass=digest(self.order[:TURNS]), end_windows="fixed")


def schedule(order, rule, seed=42):
    if (rule not in RULES or seed != 42 or len(order) != TURNS*PASSES
            or digest(order) != ORIGINAL):
        raise ValueError("Changed order or sampling rule for the nine-pass experiment")
    ranks = []
    for p in range(PASSES):
        visit = list(range(TURNS))
        if p:
            random.Random(f"{seed}/visit/{p}/order").shuffle(visit)
        ranks.extend(visit)
    return Schedule(tuple(order[i] for i in ranks), tuple(ranks), rule, seed)


def check_pass(progress, batch):
    """Verify the actual supervision before saving each completed pass."""
    visits, partial = divmod(progress["step"]*batch, TURNS)
    if partial:
        return
    if (visits > PASSES or progress.get("anchors", 0) != visits*STARTS
            or progress["rows"] != visits*LABELS):
        raise ValueError("Unexpected number of starts or valid prediction labels")


def exposure(lengths, rules=RULES):
    """Cumulative counts use the union of positions within each answer, across visits."""
    if not lengths or len(lengths) > TURNS:
        raise ValueError("Expected answer lengths from the shared first pass")
    for rule in rules:
        totals = [[0, 0, 0, 0] for _ in range(PASSES)]
        for rank, n in enumerate(lengths):
            starts, tokens = set(), set()
            draws = labels = 0
            for visit, row in enumerate(totals):
                cuts = positions(n, rank, visit, rule)
                starts.update(cuts)
                draws += len(cuts)
                for i in cuts:
                    stop = min(n, i+SLOTS)
                    labels += stop-i
                    tokens.update(range(i, stop))
                for k, value in enumerate((draws, labels, len(starts), len(tokens))):
                    row[k] += value
        for visit, (draws, labels, starts, tokens) in enumerate(totals, 1):
            yield dict(rule=rule, passes=visit, turns=len(lengths), answer_tokens=sum(lengths),
                       starts=draws, labels=labels, unique_starts=starts, unique_tokens=tokens)


def audit(root):
    from contextlib import closing
    from ..native_export_contract import TARGET
    from ..regenerated_rows import RegeneratedRows
    from .supervision import selection
    from .train import check_data
    folder = root/"data/local-round1"
    with closing(RegeneratedRows(folder/"train.jsonl", split="train", revision=TARGET)) as train, \
            closing(RegeneratedRows(folder/"validation-selection.jsonl",
                                    split="validation_selection", revision=TARGET)) as valid:
        check_data(folder, train, valid)
        order = schedule(selection(train, TURNS*PASSES), "fixed").order
        sizes = [len(train[i]["completion_ids"]) for i in order[:TURNS]]
    rows = list(exposure(sizes))
    for r in rows:
        p = r["passes"]
        if (r["answer_tokens"] != 1630622 or r["starts"] != STARTS*p
                or r["labels"] != LABELS*p
                or ((p == 1 or r["rule"] == "fixed") and r["unique_tokens"] != 626111)):
            raise ValueError("The matched supervision or original coverage changed")
    return rows


if __name__ == "__main__":
    from argparse import ArgumentParser
    import csv
    from pathlib import Path
    import sys
    parser = ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    records = audit(parser.parse_args().root)
    writer = csv.DictWriter(sys.stdout, records[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
