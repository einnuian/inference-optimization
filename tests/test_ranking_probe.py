"""Check distinct group sampling and paired progress without changing any Qwen response."""
from pathlib import Path
import json
import tempfile
import unittest

import torch

from training.reuse.artifacts import digest
from training.reuse.best import reference
from training.reuse.fork import progress_on_reference
from training.reuse.ranking_probe import DRAFTERS, POLICIES, steps, summarize, walk
from training.reuse.validation_sample import SIZE, choose, identity, origin_index, verify_splits


def turn(i):
    return dict(id=f"row-{i}", conversation_id=f"c-{i}", group_id=f"g-{i}", prompt_ids=[i, 1],
                completion_ids=[i+1], source="sample")


class ValidationSampleTests(unittest.TestCase):
    def test_source_checks_include_conversations_and_groups(self):
        train, valid = [turn(1)], [turn(2), turn(3)]
        def verify():
            source = {r["id"]: (int(r["id"] == "row-3"), identity(r)) for r in train+valid}
            return verify_splits(train, valid, source)
        self.assertEqual(verify()[1]["shared_exports"], 1)
        for field in ("group_id", "conversation_id"):
            valid[0] = turn(2)
            valid[0][field] = train[0][field]
            with self.assertRaisesRegex(ValueError, "both final splits"):
                verify()
        with self.assertRaisesRegex(ValueError, "Changed"):
            verify_splits(train, [], {"row-1": (0, identity(turn(4)))})

    def test_repeated_export(self):
        with tempfile.TemporaryDirectory() as directory:
            f = Path(directory)/"turns.jsonl"
            f.write_text(json.dumps(turn(1))+"\n")
            item = dict(directory=directory, counts={"generated": 1})
            with self.assertRaisesRegex(ValueError, "different exports"):
                origin_index(dict(generation_exports=[item, item]))

    def test_exclusions(self):
        rows = [turn(i) for i in range(10)]
        rows[1]["group_id"] = rows[0]["group_id"]
        rows[2]["prompt_ids"] = rows[0]["prompt_ids"]
        rows[3]["prompt_ids"] = [1]*1025
        rows[5]["group_id"] = rows[6]["group_id"]
        rows[7]["prompt_ids"] = rows[8]["prompt_ids"]
        excluded = {digest(rows[4]["prompt_ids"])}
        selected = choose(rows, [0], excluded, count=3)
        self.assertEqual(choose(rows, [0], excluded, count=3), selected)
        self.assertTrue(all(r["index"] >= 5 for r in selected))
        for key in ("group", "prompt"):
            self.assertEqual(len({r[key] for r in selected}), 3)
        with self.assertRaises(ValueError):
            choose(rows, [0], excluded, count=4)


class RankingProbeTests(unittest.TestCase):
    def test_advances_match_separate_tree_construction(self):
        rng = torch.Generator().manual_seed(18)
        for depth in (11, 15):
            for left in (1, 2, 12, 40):
                x = torch.randn(1, depth, 16, 16, generator=rng)
                y = torch.randint(-1, 16, (1, depth), generator=rng)
                y[:, 0] = x[0, 0, 0].argmax()
                origin = reference(x.log_softmax(-1), 31)
                out = steps(x, y, left, origin)
                for n in (15, 31):
                    for t in (1, 2):
                        tree = reference((x/t).log_softmax(-1), n)
                        expected = progress_on_reference(tree, y, torch.tensor([left]))
                        self.assertEqual(out[f"{n}-t{t}"], int(expected))
                self.assertGreaterEqual(out["shortlist"], min(left, 2))
                origin.depth[0, 0] += 1
                with self.assertRaisesRegex(ValueError, "changed"):
                    steps(x, y, left, origin)

    def test_independent_progress(self):
        read = []
        def advance(offset):
            read.append(offset)
            return {k: min(12-offset, 4 if k == "31-t1" else 3) for k in POLICIES}
        paths = walk(13, advance)
        self.assertEqual(paths["31-t1"], [4]*3)
        self.assertEqual(paths["31-t2"], [3]*4)
        self.assertEqual(read, [0, 3, 4, 6, 8, 9])
        self.assertEqual(walk(1, advance), {k: [] for k in POLICIES})
        with self.assertRaises(ValueError):
            walk(2, lambda _: dict.fromkeys(POLICIES, 2))

    def test_paired_whole_conversations(self):
        inputs = [dict(group=i, conversation=i, prompt=i) for i in range(SIZE)]
        paths = {k: [1]*4 if k != "31-t2" else [2, 2] for k in POLICIES}
        cases = [dict(prompt=i, length=5, stopped=True, paths=dict.fromkeys(DRAFTERS, paths))
                 for i in range(SIZE)]
        result = summarize(cases, inputs)
        for name in DRAFTERS:
            self.assertEqual(result[name]["saved_pct"], 50)
            self.assertEqual(result[name]["low"], 50)
            self.assertEqual(result[name]["high"], 50)
            self.assertEqual(result[name]["fewer"], SIZE)
        inputs[-1]["group"] = 0
        with self.assertRaisesRegex(ValueError, "independent"):
            summarize(cases, inputs)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            summarize(cases[:-1], inputs)
