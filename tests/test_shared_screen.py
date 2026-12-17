"""Check the training filter against fixed prompts and a synthetic arithmetic panel."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training.corpus_overlap import EvaluationIndex
from training.reuse import math_panel, shared_screen as shared


def build_for_test(index):
    # Use a small literal matcher on laptops that lack the cluster's C extension.
    index.matcher = SimpleNamespace(iter=lambda value: (
        (0, matches) for key, matches in index.postings.items() if key in value))


class SharedScreenTests(unittest.TestCase):
    def setUp(self):
        try:
            import ahocorasick  # noqa: F401
        except ImportError:
            self.use(patch.object(EvaluationIndex, "build", build_for_test))

        self.root = Path("/fixture")
        self.coverage = [{"name": str(i)} for i in range(36)]
        benchmark = EvaluationIndex()
        benchmark.add("Count all the rocks and pebbles along the river.", "benchmark")
        benchmark.build()
        self.use(patch.object(shared.prepare_corpus, "index_evaluations",
                              return_value=(benchmark, self.coverage)))

        self.questions = {
            i: {"question": "Calculate " + " ".join(f"value{i}x{j}" for j in range(16)),
                "answer": "#### 9"} for i in range(64)}
        self.use(patch.object(math_panel, "questions", return_value=self.questions))
        self.tokenizer = SimpleNamespace(
            apply_chat_template=lambda messages, **kw: list(messages[0]["content"].encode()))
        indices = math_panel.replace_overlaps(tuple(self.questions), {0})
        items = math_panel.encode(self.tokenizer, [self.questions[i] for i in indices])
        self.receipt = dict(status="passed", excluded={"train": [0]}, identity=math_panel.receipt(items, indices))
        self.use(patch.object(math_panel, "read", return_value=self.receipt))
        receipt = self.root / shared.STUDY / "panel.json"
        self.use(patch.object(shared, "read", side_effect=lambda path: (
            self.receipt if path == receipt else json.loads(path.read_text()))))
        self.hashes = {receipt: shared.RECEIPT_SHA, shared.PANEL: shared.sha_file(shared.PANEL)}
        self.use(patch.object(shared, "sha_file", side_effect=self.hashes.__getitem__))

    def use(self, context):
        context.start()
        self.addCleanup(context.stop)

    def build(self):
        return shared.build_screen(self.root, {"evaluation_coverage": self.coverage.copy()}, self.tokenizer)

    def test_registered_prompts_and_both_warmups(self):
        screen, report = self.build()
        self.assertEqual(report["registered_files"], 36)
        self.assertEqual(report["released_prompts"], 32)
        self.assertEqual(report["released_warmups"], 2)
        self.assertTrue(screen.hit("A quote. Count ALL the rocks and pebbles along the river. Done."))
        for row in shared.read(shared.PANEL)["rows"]:
            self.assertTrue(screen.hit(row["messages"][0]["content"]), row["id"])
        self.assertFalse(screen.hit("The user writes a different question."))
        json.dumps(report)

    def test_math_uses_replacement_and_matches_twelve_words(self):
        screen, report = self.build()
        self.assertEqual(report["arithmetic_questions"], 32)
        self.assertEqual(report["arithmetic_indices"][0], 32)
        self.assertFalse(screen.hit(self.questions[0]["question"]))
        words = self.questions[32]["question"].split()[3:15]
        self.assertTrue(screen.hit("Answer follows. " + " ... ".join(words).upper()))
        self.assertFalse(screen.hit(" ".join(words[1:])))

    def test_changed_sources_fail(self):
        with self.assertRaisesRegex(ValueError, "inventory"):
            shared.build_screen(self.root, {"evaluation_coverage": list(reversed(self.coverage))}, self.tokenizer)
        self.coverage.pop()
        with self.assertRaisesRegex(ValueError, "inventory"):
            self.build()
        self.coverage.append({"name": "35"})
        for path in self.hashes:
            with self.subTest(path=path), patch.dict(self.hashes, {path: "changed"}):
                with self.assertRaisesRegex(ValueError, "changed"):
                    self.build()
        self.receipt["identity"]["indices"] = tuple(range(32))
        with self.assertRaisesRegex(ValueError, "Different questions"):
            self.build()
