"""Test whether a draft adds information beyond the latest confirmed token."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import fmean

from .matched_calls import audit


@dataclass(frozen=True)
class Probe:
    question: int
    start: int
    anchor: int
    truth: tuple
    draft: tuple


def extract(question, answer, records):
    audit(records, answer, fixed=True)
    if any(type(t) is not int or not 0 <= t < 151936 for r in records for t in r["guesses"]):
        raise ValueError("Invalid draft vocabulary")
    return [Probe(question, r["start"], answer[r["start"]], tuple(answer[r["start"]+1:r["start"]+8]),
                  tuple(r["guesses"])) for r in records]


def lengths(truth, proposal):
    """Count only the contiguous matches before the first error."""
    for i, x in enumerate(truth):
        if proposal[i] != x:
            return i
    return len(truth)


def distribution(probes):
    if not probes or len({(p.question, p.start) for p in probes}) != len(probes):
        raise ValueError("Expected identified common positions")
    if any(len(p.draft) != 7 or not 1 <= len(p.truth) <= 7 for p in probes):
        raise ValueError("A fixed probe must include the next label and seven guesses")
    first = Counter(p.draft[0] for p in probes)
    blocks = Counter(p.draft for p in probes)
    mode = min(first, key=lambda t: (-first[t], t))
    return dict(questions=len({p.question for p in probes}), starts=len(probes),
                distinct_anchors=len({p.anchor for p in probes}), distinct_first=len(first),
                mode_id=mode, mode_starts=first[mode], distinct_tokens=len({t for p in probes for t in p.draft}),
                distinct_blocks=len(blocks), most_common_block=max(blocks.values()),
                correct_first=sum(p.draft[0] == p.truth[0] for p in probes),
                prefix_hits=sum(lengths(p.truth, p.draft) for p in probes))


def switches(probes):
    """Compare each start to proposals after the same token on other questions.

    Each eligible question supplies equal donor weight, split evenly over that
    donor's qualifying positions. Require seven reference tokens on both sides.
    """
    by_anchor = defaultdict(lambda: defaultdict(list))
    for p in probes:
        if len(p.truth) == 7:
            by_anchor[p.anchor][p.question].append(p)
    result = []
    for token, pool in sorted(by_anchor.items()):
        if len(pool) < 2:
            continue
        for question, recipients in sorted(pool.items()):
            donors = [rows for q, rows in sorted(pool.items()) if q != question]

            def mean(fn):
                return fmean(fmean(fn(x.draft) for x in rows) for rows in donors)

            for p in recipients:
                true_len = lengths(p.truth, p.draft)
                result.append(dict(question=question, start=p.start, donors=len(donors),
                                   samples=sum(map(len, donors)), same_first=mean(lambda d: d[0] == p.draft[0]),
                                   same_block=mean(lambda d: d == p.draft), own_first=int(true_len > 0),
                                   other_first=mean(lambda d: d[0] == p.truth[0]), own_length=true_len,
                                   other_length=mean(lambda d: lengths(p.truth, d))))
    return sorted(result, key=lambda r: (r["question"], r["start"]))


def means(rows):
    if not rows:
        return dict(eligible=0, covered_questions=0)
    keys = ("same_first", "same_block", "own_first", "other_first", "own_length", "other_length")
    result = {k: fmean(r[k] for r in rows) for k in keys}
    return dict(eligible=len(rows), covered_questions=len({r["question"] for r in rows}), **result,
                gain_first=result["own_first"]-result["other_first"],
                gain_length=result["own_length"]-result["other_length"])


def compare(methods):
    if not methods:
        raise ValueError("Missing controls")
    table, positions, expected = [], [], None
    for name, probes in methods.items():
        key = sorted((p.question, p.start, p.anchor, p.truth) for p in probes)
        if expected is not None and key != expected:
            raise ValueError("The comparison requires identical visible tokens and labels")
        expected = key
        stats = distribution(probes)
        changes = switches(probes)
        table.append(dict(method=name, **stats, **means(changes)))
        positions.extend(dict(method=name, **r) for r in changes)
    return table, positions
