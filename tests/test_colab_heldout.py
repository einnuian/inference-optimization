"""CPU unit tests for colab_heldout_eval.py and colab_concurrent_eval.py."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from training.reuse import colab_concurrent_eval as cmod
from training.reuse import colab_heldout_eval as mod


class TestColabHeldoutEval(unittest.TestCase):
    def test_overlap_matcher_exact_and_12word_span(self):
        cands = {
            "a": "Janet has three apples and gives two to Bob today.",
            "b": "Calculate the sum of one two three four five six seven eight nine ten eleven twelve thirteen.",
            "c": "Completely unrelated geometry triangle question.",
        }
        matcher = mod.OverlapMatcher(cands)
        self.assertEqual(matcher.match("janet has three apples and gives two to bob today."), {"a"})
        self.assertEqual(
            matcher.match("Prefix one two three four five six seven eight nine ten eleven twelve suffix"),
            {"b"},
        )
        self.assertEqual(matcher.match("Another problem about chemistry."), set())

    def test_select_stratified_excludes_prior_and_dev_overlap(self):
        rows = [
            {"id": f"item/{i}", "text": f"Unique problem number {i} " + ("x " * (i % 10))}
            for i in range(40)
        ]
        dev_phrase = " ".join(f"word{j}" for j in range(15))
        rows[20]["text"] = f"Overlap check {dev_phrase} end."
        chosen, stats = mod.select_stratified(
            rows,
            task="test",
            id_fn=lambda r: r["id"],
            bare_fn=lambda r: r["text"],
            blocked_ids={"item/0", "item/1"},
            dev_texts=[f"Earlier dev {dev_phrase} tail"],
            total=16,
        )
        ids = {r["id"] for r in chosen}
        self.assertEqual(len(chosen), 16)
        self.assertEqual(len(ids), 16)
        self.assertNotIn("item/0", ids)
        self.assertNotIn("item/1", ids)
        self.assertNotIn("item/20", ids)
        self.assertEqual(stats["blocked_prior_ids"], 2)
        self.assertEqual(stats["excluded_dev_overlap"], 1)
        for q in range(4):
            self.assertEqual(sum(1 for r in chosen if r["_stratum"] == f"q{q}"), 4)
        self.assertEqual([r["_stratum"] for r in chosen[:4]], ["q0", "q1", "q2", "q3"])

    def test_select_mtbench_balanced_and_excludes_prior(self):
        rows = []
        qid = 81
        for cat in mod.MTBENCH_CATEGORIES:
            for k in range(10):
                rows.append({
                    "_id": f"mt-bench/{qid}",
                    "question_id": qid,
                    "category": cat,
                    "turns": [f"Unique {cat} question number {k} asking about concept {qid}."],
                })
                qid += 1
        chosen, stats = mod.select_mtbench(rows, dev_texts=[], total=48)
        self.assertEqual(len(chosen), 48)
        self.assertEqual(len({r["_id"] for r in chosen}), 48)
        for cat in mod.MTBENCH_CATEGORIES:
            self.assertEqual(stats["counts_by_category"][cat], 6)
        self.assertFalse({r["_id"] for r in chosen} & mod.PRIOR_MTBENCH)

    def test_shapley_identity_and_bootstrap(self):
        strata = ["q0", "q1", "q2", "q3"] * 4
        c15 = [10.0] * 16
        c31 = [7.0] * 16   # depth saves 3s on chain
        t15 = [8.0] * 16   # branch saves 2s at d=15
        t31 = [6.0] * 16   # total saved = 4s
        sh = mod.shapley_decomposition(strata, c15, c31, t15, t31, trials=1000, seed=7)
        self.assertAlmostEqual(sh["depth_seconds"] + sh["branch_seconds"], sh["delta_seconds"], places=9)
        self.assertAlmostEqual(sh["depth_seconds"], 16 * 2.5, places=9)
        self.assertAlmostEqual(sh["branch_seconds"], 16 * 1.5, places=9)
        self.assertAlmostEqual(sh["depth_share_pct"], 62.5, places=6)
        self.assertAlmostEqual(sh["branch_share_pct"], 37.5, places=6)
        self.assertAlmostEqual(sh["depth_share_low_pct"], 62.5, places=6)
        self.assertEqual(sh["depth_gt_branch_prompts"], 16)

    def test_dev_texts_load_from_repo(self):
        repo_root = Path(__file__).resolve().parents[1]
        texts = mod.load_dev_texts(repo_root)
        self.assertGreaterEqual(len(texts), 60)

    def test_score_gsm8k(self):
        self.assertEqual(mod.score_gsm8k("So answer is \\boxed{1,234}.", "1234", True), "correct")
        self.assertEqual(mod.score_gsm8k("So \\boxed{5}.", "10", True), "wrong")
        self.assertEqual(mod.score_gsm8k("No box here.", "10", True), "no_box")
        self.assertEqual(mod.score_gsm8k("\\boxed{abc}", "10", True), "invalid_box")
        self.assertEqual(mod.score_gsm8k("\\boxed{10}", "10", False), "capped")

    def test_strip_code_fences(self):
        fenced = "Here is the code:\n```python\n    return a + b\n```\n"
        self.assertEqual(mod.strip_code_fences(fenced), "    return a + b\n")
        raw = "    return a + b\n"
        self.assertEqual(mod.strip_code_fences(raw), raw)
        unclosed = "```python\n    return a + b\n"
        self.assertEqual(mod.strip_code_fences(unclosed), "    return a + b\n")

    def test_humaneval_subprocess_grader(self):
        prompt = "def add(a: int, b: int) -> int:\n    \"\"\"Add two ints.\"\"\"\n"
        test = "def check(candidate):\n    assert candidate(2, 3) == 5\n"
        self.assertEqual(mod.grade_humaneval_subprocess(prompt, "    return a + b\n", test, "add", True), "correct")
        self.assertEqual(mod.grade_humaneval_subprocess(prompt, "    return a - b\n", test, "add", True), "code_fail")
        self.assertEqual(mod.grade_humaneval_subprocess(prompt, "    return (a +\n", test, "add", True), "code_syntax")
        self.assertEqual(mod.grade_humaneval_subprocess(prompt, "    raise ValueError('x')\n", test, "add", True), "code_runtime")
        self.assertEqual(mod.grade_humaneval_subprocess(prompt, "    while True: pass\n", test, "add", True, timeout_s=0.5), "code_timeout")
        self.assertEqual(mod.grade_humaneval_subprocess(prompt, "    return a + b\n", test, "add", False), "capped")
        # HumanEval/32-style helper referenced inside check()
        helper_prompt = "def helper(x):\n    return x * 2\n\ndef f(x):\n"
        helper_test = "def check(candidate):\n    assert candidate(3) == helper(3)\n"
        self.assertEqual(mod.grade_humaneval_subprocess(helper_prompt, "    return helper(x)\n", helper_test, "f", True), "correct")

    def test_stratified_bootstrap_ci(self):
        strata = ["q0", "q1", "q2", "q3"] * 4
        ref = [10.0] * 16
        cand = [1.0] * 16
        ok = [2] * 16
        ci = mod.stratified_bootstrap_ci(strata, cand, ref, ok, ok, trials=2000, seed=42)
        self.assertAlmostEqual(ci["saved_pct"], 90.0, places=6)
        self.assertAlmostEqual(ci["speedup"], 10.0, places=6)
        self.assertAlmostEqual(ci["saved_per_correct_pct"], 90.0, places=6)
        self.assertEqual(ci["defined_cost_resamples"], 2000)

    def test_summarize_and_export_roundtrip_with_mtbench_and_shapley(self):
        class FakeTok:
            def decode(self, ids, **kwargs):
                return "    return a + b\n" if ids[0] == 99 else "final \\boxed{42}"

        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            gsm_items = [
                mod.EvalItem(i, f"gsm8k/test/{i+10}", "gsm8k", f"q{i%4}", f"q{i}", f"q{i}", gold="42")
                for i in range(4)
            ]
            he_items = [
                mod.EvalItem(
                    i, f"HumanEval/{i+10}", "humaneval", f"q{i%4}",
                    "def add(a, b):\n", "def add(a, b):\n",
                    test_code="def check(c):\n    assert c(1, 2) == 3\n",
                    entry_point="add", canonical_solution="    return a + b\n",
                )
                for i in range(4)
            ]
            mt_items = [
                mod.EvalItem(i, f"mt-bench/{i+200}", "mt-bench", mod.MTBENCH_CATEGORIES[i], f"m{i}", f"m{i}")
                for i in range(4)
            ]
            sec_map = {
                "target/serial": 10.0,
                mod.C15: 2.0,
                mod.C31: 1.5,
                mod.T15: 1.6,
                mod.T31: 1.2,
            }
            for task, items, tok0 in (("gsm8k", gsm_items, 1), ("humaneval", he_items, 99), ("mt-bench", mt_items, 5)):
                lines = []
                for rep in range(2):
                    for i in range(4):
                        for pos, (k, p) in enumerate(mod.ARMS):
                            mname = f"{k}/{p}"
                            lines.append(json.dumps({
                                "task": task, "method": mname, "repeat": rep, "index": i, "order": pos,
                                "prompt_id": items[i].id, "prompt_tokens": 20, "seconds": sec_map[mname],
                                "ids": [tok0, 2, 3, 999], "rounds": 3 if mname == "target/serial" else 1,
                                "accepted": 0 if mname == "target/serial" else 2, "trace": "abc",
                            }))
                (out / f"{task}_timing.jsonl").write_text("\n".join(lines) + "\n")
            totals, comps, shap = mod.summarize_and_export(
                out, gsm_items, he_items, mt_items, FakeTok(), [999], {"status": "test"}
            )
            self.assertEqual(len(totals), 15)
            self.assertEqual(len(shap), 3)
            for s in shap:
                self.assertAlmostEqual(s["depth_seconds"] + s["branch_seconds"], s["delta_seconds"], places=9)
            self.assertTrue((out / "gsm8k-4-a100.csv").exists())
            self.assertTrue((out / "humaneval-4-a100.csv").exists())
            self.assertTrue((out / "mtbench-4-a100.csv").exists())
            self.assertTrue((out / "shapley.csv").exists())

    def test_summarize_concurrent(self):
        class FakeTok:
            def decode(self, ids, **kwargs):
                return "final \\boxed{42}"

        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            items = [
                mod.EvalItem(i, f"gsm8k/test/{i+10}", "gsm8k", f"q{i%4}", f"q{i}", f"q{i}", gold="42")
                for i in range(4)
            ]
            raw = []
            for mname, _ in cmod.METHODS:
                sec = 4.0 if mname == "target/serial" else 1.0
                raw.append({
                    "mode": "group4", "method": mname, "repeat": 0, "group_id": "g0",
                    "indices": [0, 1, 2, 3], "seconds": sec,
                    "first": [0.05, 0.06, 0.07, 0.08], "ready": [sec] * 4,
                    "calls": 10 if mname == "target/serial" else 2,
                    "ids": [[1, 2, 3, 999]] * 4, "steps": [[]] * 4,
                })
                for i in range(4):
                    raw.append({
                        "mode": "single", "method": mname, "repeat": 0, "group_id": str(i),
                        "indices": [i], "seconds": sec / 2,
                        "first": [0.04], "ready": [sec / 2],
                        "calls": 10 if mname == "target/serial" else 2,
                        "ids": [[1, 2, 3, 999]], "steps": [[]],
                    })
            req, tot, comp = cmod.summarize_concurrent(out, items, FakeTok(), [999], raw, {"ok": True})
            self.assertEqual(len(req), 32)
            self.assertEqual(len(tot), 8)
            self.assertTrue(all(r["exact"] == 4 and r["correct"] == 4 for r in tot))
            g_ar = next(r for r in tot if r["mode"] == "group4" and r["method"] == "target/serial")
            g_t = next(r for r in tot if r["mode"] == "group4" and "tree" in r["method"])
            self.assertAlmostEqual(g_t["speedup_vs_ar"], 4.0, places=6)
            self.assertAlmostEqual(g_ar["otps"], 4.0, places=6)
            self.assertTrue((out / "concurrent-a100-totals.csv").exists())


if __name__ == "__main__":
    unittest.main()
