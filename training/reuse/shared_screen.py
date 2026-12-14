"""Screen prompts and replies against the benchmarks and both development panels."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .. import corpus_overlap, prepare_corpus
from ..corpus_sources import sha_file
from . import math_panel
from .artifacts import PANEL, PANEL_SHA, digest, read

STUDY = Path("research-reuse-dec12/offline/0472c3c6e997cc06997bc88af0e614d733f66883/14372867-0")
RECEIPT_SHA = "fd90cabdfe820c7560332a8d2e55440eb8618717467def4450f3b7abfee53a71"


@dataclass(frozen=True)
class Screen:
    benchmarks: corpus_overlap.EvaluationIndex
    development: corpus_overlap.EvaluationIndex
    arithmetic: math_panel.Overlap

    def hit(self, text: str) -> bool:
        """Check one raw text using each panel's original normalization rules."""
        value = corpus_overlap.normalized(text)
        return bool(self.benchmarks.match(value) or self.development.match(value)
                    or self.arithmetic.match(text))


def build_screen(root: Path, corpus: dict, tokenizer) -> tuple[Screen, dict]:
    """Verify all evaluation sources once before workers start screening the corpus."""
    benchmarks, coverage = prepare_corpus.index_evaluations(
        root / "benchmarks", root / "data/raw", root / "data/speed-v11-native")
    if len(coverage) != 36 or coverage != corpus["evaluation_coverage"]:
        raise ValueError("Benchmark inventory changed")

    if sha_file(PANEL) != PANEL_SHA:
        raise ValueError("Development prompts changed")
    rows = read(PANEL)["rows"]
    development = corpus_overlap.EvaluationIndex()
    for row in rows:
        for message in row["messages"]:
            development.add(message["content"], row["id"])
    development.build()

    # The final arithmetic panel includes replacements for overlapping questions.
    study = root / STUDY
    receipt = study / "panel.json"
    if sha_file(receipt) != RECEIPT_SHA:
        raise ValueError("Arithmetic panel receipt changed")
    math_panel.verified(root, tokenizer, study)
    indices = read(receipt)["identity"]["indices"]
    questions = math_panel.questions(root / "research-reuse-dec12/inputs/gsm-train.jsonl")
    if len(indices) != 32 or len(set(indices)) != 32:
        raise ValueError("Expected 32 distinct arithmetic questions")
    arithmetic = math_panel.Overlap({i: questions[i] for i in indices})
    report = dict(registered_files=len(coverage), registered_sha256=digest(coverage),
                  released_prompts=len(rows), released_sha256=PANEL_SHA,
                  released_warmups=sum(row["source"] == "qualification" for row in rows),
                  arithmetic_questions=len(indices), arithmetic_receipt_sha256=RECEIPT_SHA,
                  arithmetic_indices=indices)
    return Screen(benchmarks, development, arithmetic), report
