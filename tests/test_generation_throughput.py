from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training import benchmark_generation as bench, regenerate_turns as original, rolling_generation as rolling


def row(cid, prompts):
    turns = []
    for prompt in prompts:
        turns.extend([{"from": "human", "value": prompt}, {"from": "gpt", "value": "original answer"}])
    return dict(id=cid, conversation_id=cid, group_id="g" + cid, source="test", split="train",
                original_conversations=turns)


class Teacher:
    stop_ids = [1, 2]
    tokenizer = SimpleNamespace(eos_token_id=1)

    def __init__(self, stop_on=None):
        self.pending = {}
        self.events = []
        self.stop_on = stop_on
        self.stopped = False

    def encode(self, history):
        if history[-1]["content"] == "overlong":
            return [3] * 8192
        if history[-1]["content"] == "capped":
            return [4] * 8190
        return list(" ".join(m["content"] for m in history).encode())

    def decode(self, ids):
        return "regenerated-" + str(ids[0])

    def answer(self, req):
        token = 3 + req["seed"] % 120
        if req["cap"] < 4:
            return req["ids"], [token] * req["cap"], "length", None
        terminal = 1 if req["pos"] == 1 else 2
        return req["ids"], [token, terminal], "stop", None if terminal == 1 else terminal

    def generate(self, requests):
        return [self.answer(r) for r in requests]

    def submit(self, key, req):
        assert key not in self.pending
        self.events.append(("submit", key))
        self.pending[key] = req

    def step(self):
        # Keep the oldest conversation running until all of its peers finish.
        key = next(reversed(self.pending))
        self.events.append(("finish", key))
        self.stopped = self.stop_on == key
        return [(key, self.answer(self.pending.pop(key)))]

    def abort(self, keys):
        self.events.extend(("abort", k) for k in keys)
        for key in keys:
            self.pending.pop(key)


class ThroughputTest(unittest.TestCase):
    def setUp(self):
        self.rows = [(3, row("a", ["slow"])), (7, row("b", ["first", "second"])),
                     (11, row("c", ["overlong", "blocked"])), (12, row("d", ["capped"])),
                     (19, row("e", []))]
        self.revision = "b" * 40

    def test_replenishes_during_long_request_and_publishes_identical_ordered_exports(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = {}
            for kind, runner in (("fixed", bench.fixed_generation), ("rolling", rolling.run_rolling)):
                directory = Path(temp) / kind
                with sqlite3.connect(":memory:") as db:
                    teacher = Teacher()
                    original.bind(db, {"kind": kind})
                    self.assertTrue(runner(db, self.rows, teacher, self.revision, 2, lambda: False))
                    manifest = original.publish(db, directory, {"kind": kind})
                    counts = bench.record_stats(db, teacher, self.revision)
                self.assertEqual(manifest["counts"], {"generated": 4, "skipped": 3})
                self.assertEqual(counts["length_turns"], 1)
                self.assertEqual(counts["stop_turns"], 3)
                paths[kind] = directory
            events = teacher.events
            self.assertLess(events.index(("submit", "7/3")), events.index(("finish", "3/1")))
            self.assertLess(events.index(("submit", "12/1")), events.index(("finish", "3/1")))
            for name in ("turns.jsonl", "skips.jsonl"):
                self.assertEqual((paths["rolling"] / name).read_bytes(), (paths["fixed"] / name).read_bytes())
            rows = [json.loads(x) for x in (paths["rolling"] / "turns.jsonl").read_text().splitlines()]
            self.assertEqual([(r["conversation_index"], r["turn_index"]) for r in rows], [(3, 1), (7, 1), (7, 3), (12, 1)])
            self.assertEqual(bytes(rows[2]["prompt_ids"]).decode(), f"first regenerated-{rows[1]['completion_ids'][0]} second")
            self.assertEqual([json.loads(x)["reason"] for x in (paths["rolling"] / "skips.jsonl").read_text().splitlines()],
                             ["overlong-prompt", "earlier-turn-exceeded-context", "no-original-assistant-slot"])

    def test_interruption_aborts_unfinished_work_and_restart_replays_committed_turn(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state.sqlite"
            identity = {"revision": self.revision, "pool": 2}
            with sqlite3.connect(state) as db:
                original.bind(db, identity)
                teacher = Teacher(stop_on="7/1")
                self.assertFalse(rolling.run_rolling(db, self.rows, teacher, self.revision, 2, lambda: teacher.stopped))
                self.assertEqual(teacher.events[-1], ("abort", "3/1"))
                self.assertEqual(list(db.execute("SELECT idx,pos FROM turns")), [(7, 1)])
            with sqlite3.connect(state) as db:
                original.bind(db, identity)
                restart = Teacher()
                self.assertTrue(rolling.run_rolling(db, self.rows, restart, self.revision, 2, lambda: False))
                self.assertIn(("submit", "7/3"), restart.events)
                self.assertNotIn(("submit", "7/1"), restart.events)
                self.assertIn(("submit", "3/1"), restart.events)
                final = original.publish(db, Path(tmp) / "resumed", identity)
            with sqlite3.connect(":memory:") as db:
                original.bind(db, identity)
                self.assertTrue(bench.fixed_generation(db, self.rows, Teacher(), self.revision, 2, lambda: False))
                self.assertEqual(final, original.publish(db, Path(tmp) / "ref", identity))

    def test_invalid_stops_are_rejected_including_eos_exactly_at_cap(self):
        for answer, reason, stop, cap in [([7, 1], "stop", None, 2), ([7, 2], "stop", 2, 2),
                                          ([7, 7], "length", None, 2)]:
            rolling.check_stop(answer, reason, stop, cap, [1, 2], 1)
        for answer, reason, stop, cap in [([1, 7], "length", None, 2), ([7, 1], "length", None, 2),
                                          ([7, 2], "stop", None, 2), ([7, 1], "stop", 1, 2),
                                          ([7], "length", None, 2), ([8], "abort", None, 2)]:
            with self.subTest(answer=answer, reason=reason, stop=stop), self.assertRaises(ValueError):
                rolling.check_stop(answer, reason, stop, cap, [1, 2], 1)

    def test_sparse_panel_preserves_indices_and_rejects_cross_split_or_misidentified_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "source"
            raw = [row(str(i), ["turn"]) for i in range(520)]
            src.write_text("".join(json.dumps(v) + "\n" for v in raw))
            path = Path(tmp) / "panel"
            expected = [[i, str(i)] for i in range(4, 516, 2)]
            path.write_text(json.dumps(expected))
            self.assertEqual([[i, v["id"]] for i, v in bench.read_panel(src, 0, path)], expected)
            expected[1][1] = "other"
            path.write_text(json.dumps(expected))
            with self.assertRaises(ValueError):
                bench.read_panel(src, 0, path)
            raw[4]["split"] = "test"
            src.write_text("".join(json.dumps(v) + "\n" for v in raw))
            with self.assertRaises(ValueError):
                bench.read_panel(src, 4)

    def test_comparison_distinguishes_sampling_history_and_metadata_changes(self):
        a = {("c", 1): ("generated", "p1", "a1", ("stop", None), 9, "same"),
             ("c", 3): ("generated", "p2", "a2", ("stop", None), 8, "same"),
             ("d", 1): ("generated", "p1", "a1", ("stop", None), 9, "same")}
        b = {("c", 1): ("generated", "p1", "b1", ("stop", None), 9, "same"),
             ("c", 3): ("generated", "p3", "b2", ("length", None), 7, "same"),
             ("d", 1): ("generated", "bad", "a1", ("stop", None), 9, "changed")}
        result = bench.compare_records(a, b)
        self.assertEqual(result["different_conversations"], 2)
        counts = result["difference_counts"]
        for key in ("completion_at_same_prompt", "prompt_after_prior_difference", "unexplained_prompt",
                    "completion_at_different_prompt", "identity_or_policy", "completion_cap", "terminal_reason"):
            self.assertEqual(counts[key], 1)
        self.assertTrue(bench.compare_records(a, a)["exact_turn_records"])
        self.assertEqual(result["structural_failure_counts"], {"identity_or_policy": 1, "unexplained_prompt": 1})

    def test_metadata_does_not_explain_a_later_prompt_and_failed_arms_have_no_speedup(self):
        first = ("generated", "p1", "a1", ("stop", None), 9, "original")
        second = ("generated", "p2", "a2", ("stop", None), 8, "original")
        fixed = {("c", 1): first, ("c", 3): second}
        invalid = {("c", 1): (*first[:-1], "changed"), ("c", 3): (second[0], "wrong", *second[2:])}
        # A changed sample may alter the next prompt and may cause it to exceed the context limit.
        sampled = {("c", 1): (first[0], first[1], "b1", *first[3:]), ("c", 3): ("skipped", "overlong")}
        stats = {"uninterrupted_fresh_run": True, "generation_seconds": 2, "completion_tokens_per_second": 10}
        def signatures(directory):
            name = directory.name
            ident = {"panel": [1], "arm": name, "batch_size": bench.ARMS[name]}
            return ident, stats, {"fixed16": fixed, "rolling16": invalid, "rolling32": sampled}[name]

        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "signatures", signatures), redirect_stdout(io.StringIO()):
            bench.compare(Path(tmp))
            reports = json.loads((Path(tmp) / "comparison.json").read_bytes())["comparisons_to_fixed16"]
        bad, valid = reports["rolling16"], reports["rolling32"]
        self.assertEqual(bad["structural_failure_counts"], {"identity_or_policy": 1, "unexplained_prompt": 1})
        self.assertEqual(bad["timing_status"], "structural_comparison_failed")
        self.assertNotIn("generation_wall_speedup", bad)
        self.assertNotIn("completion_throughput_ratio", bad)
        self.assertTrue(valid["structural_checks_passed"])
        self.assertFalse(valid["exact_turn_records"])
        self.assertEqual(valid["generation_wall_speedup"], 1)
        self.assertEqual(valid["completion_throughput_ratio"], 1)

    def test_structural_checks_count_missing_slots_and_impossible_metadata(self):
        generated = ("generated", "p", "a", ("stop", None), 2, "original")
        skipped = ("skipped", "overlong")
        baseline = {("a", 1): generated, ("b", 1): generated, ("c", 1): skipped, ("d", 1): generated}
        candidate = {("b", 1): skipped, ("c", 1): ("skipped", "other"),
                     ("d", 1): ("generated", "p", "a", ("length", None), 3, "original")}
        diff = bench.compare_records(baseline, candidate)
        self.assertEqual(diff["structural_failure_counts"],
                         {"missing_slot": 1, "slot_outcome_without_prior_history_change": 1,
                          "skip_detail_without_prior_history_change": 1, "cap_at_same_prompt": 1,
                          "terminal_reason_at_same_completion": 1})

    def test_three_arm_driver_audits_exports_and_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            revision = bench.audit_generation.REVISION
            model = root / revision
            model.mkdir()
            (model / "config.json").write_text('{"eos_token_id":1}')
            (model / "generation_config.json").write_text('{"eos_token_id":[1,2]}')
            snapshot = dict(model_id="Qwen/Qwen3-8B", revision=revision, path=str(model), verified_sha256={})
            (root / "teacher-snapshot.json").write_text(json.dumps(snapshot))
            corpus = root / "data/grouped-final"
            corpus.mkdir(parents=True)
            rows = [row(str(i), ["short", "again"]) for i in range(256)]
            source = corpus / "train-10k.jsonl"
            source.write_text("".join(json.dumps(item) + "\n" for item in rows))
            manifest = {"coverage_status": "registered-native-protocol",
                        "files": {source.name: original.sha_file(source)}}
            (corpus / "manifest.json").write_text(json.dumps(manifest))
            stack.enter_context(patch.object(bench.data_stages, "verify_corpus"))
            stack.enter_context(patch.object(bench, "verify_snapshot", return_value={}))
            stack.enter_context(patch.object(bench.signal, "signal"))
            stack.enter_context(patch.object(bench.metadata, "version",
                                            side_effect={"vllm": "0.25.1", "torch": "2.11.0", "transformers": "test"}.__getitem__))
            stack.enter_context(patch.object(original, "VllmTeacher", side_effect=lambda *_: Teacher()))
            stack.enter_context(patch.object(rolling, "RollingTeacher", side_effect=lambda *_: Teacher()))
            device = SimpleNamespace(name="Fake", total_memory=100, uuid="fake-gpu")
            cuda = SimpleNamespace(device_count=lambda: 1, is_bf16_supported=lambda: True,
                                   get_device_properties=lambda _: device, get_device_capability=lambda _: (9, 0),
                                   mem_get_info=lambda _: (25, 100))
            fake_torch = SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda="test"))
            stack.enter_context(patch.dict("sys.modules", torch=fake_torch))
            stack.enter_context(redirect_stdout(io.StringIO()))
            trial = root / "qualification/generation-throughput/test"
            for arm in bench.ARMS:
                args = SimpleNamespace(arm=arm, root=root, panel=None, start_index=0)
                self.assertEqual(bench.run_arm(args, trial / arm), 0)
            bench.compare(trial)
            report = json.loads((trial / "comparison.json").read_bytes())
            self.assertTrue(report["comparisons_to_fixed16"]["rolling32"]["exact_turn_records"])
            result = report["arms"]["rolling16"]
            self.assertEqual(result["counts"]["generated_turns"], 512)
            self.assertEqual(result["peak_sampled_device_bytes"], 75)
            self.assertGreater(result["completion_tokens_per_second"], 0)
            (trial / "rolling32/export/skips.jsonl").write_text("tamper")
            with self.assertRaises(ValueError):
                bench.compare(trial)
