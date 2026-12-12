from itertools import product
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from training.reuse.decode import Block, decode_head
from training.reuse.length_routes import table
from training.reuse.on_path import aligned, ideal, interventions, rank_path, stages

ROOT = Path(__file__).resolve().parents[1] / "measurements/results/qwen3-draft-reuse"


def length(a, b):
    return next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), len(b))


class TestPathRanks(unittest.TestCase):
    def setUp(self):
        self.bias = torch.tensor([[3.0, 3.0, 0.0], [0.0, 1.0, 3.0], [2.0, 1.0, 2.0]])
        self.head = SimpleNamespace(
            markov_head_type="vanilla", compute_step_bias=lambda prev, hidden: self.bias[prev]
        )
        self.base = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, -2.0, 1.0], [-1.0, 0.0, 1.0]]])
        self.anchor = torch.tensor([0])
        self.block = Block(
            decode_head(SimpleNamespace(markov_head=self.head), self.base, self.anchor), self.base
        )

    def proposal(self, alternative):
        prev = 0
        seq = []
        for j, v in enumerate(self.base[0]):
            prev = int((v + self.bias[prev]).argsort(descending=True, stable=True)[int(alternative == j)])
            seq.append(prev)
        return seq

    def test_two_equal_size_trees_match_brute_force(self):
        main, other = self.proposal(-1), self.proposal(0)
        leaves = [self.proposal(j)[: j + 1] for j in range(4)]
        for n in range(1, 5):
            for gold in product(range(3), repeat=n):
                ranks = rank_path(self.head, self.block, self.anchor, gold)
                results = interventions(ranks)
                self.assertEqual(results["matches"], length(main, gold))
                self.assertEqual(results["root_pair"], max(length(p, gold) for p in [main, other]))
                self.assertEqual(
                    results["side_leaves"], max(length(p, gold[: len(p)]) for p in [main] + leaves)
                )

    def test_follow_real_predecessors_after_a_wrong_prediction(self):
        # Token 1 ties with 0 on the leading row. Greedy decoding chooses 0.
        # Given 1, the transition at the next slot chooses 2.
        ranks = rank_path(self.head, self.block, torch.tensor([0, 1, 0, 1]), [1, 2, 2])
        self.assertEqual(ranks, [2, 1, 1])
        r = interventions(ranks)
        self.assertEqual((r["matches"], r["root_pair"], r["side_leaves"]), (0, 3, 1))
        # Changing later recorded inputs has no effect.
        self.assertEqual(ranks, rank_path(self.head, self.block, self.anchor, [1, 2, 2]))
        self.assertEqual(interventions([1, 3, 1])["supply_one_error"], 3)
        self.assertEqual(interventions([1, 3, 1])["side_leaves"], 1)
        self.assertEqual(ideal([0, 1, 0, 1])["supply_first"], 2)
        self.assertEqual(ideal([1, 1])["supply_one_error"], 2)

    def test_collect_ranks_after_the_draft_and_ignore_later_recorded_tokens(self):
        from test_compact import Frozen, TOY
        from training.reuse.compact import Compact
        from training.reuse.diagnostic import compact_score

        torch.manual_seed(420)
        model, target = Compact(TOY).eval(), Frozen()
        frame = dict(
            memory=[torch.randn(TOY.window, TOY.target) for _ in TOY.taps],
            previous=torch.tensor([9, 5, 8, 5, 9]),
            greedy=[5, 8, 1, 3],
        )
        gold = target.head(torch.randn(5, TOY.target))
        with torch.no_grad():
            ordinary = compact_score(model, target, frame, gold)
            traced = compact_score(model, target, frame, gold, trace_ranks=True)
            ranks = traced.pop("greedy_ranks")
            self.assertEqual(ordinary, traced)
            self.assertEqual(len(ranks), len(frame["greedy"]))
            self.assertEqual(interventions(ranks)["matches"], ordinary["hits"])
            frame["previous"][1:] = 0
            other = compact_score(model, target, frame, gold, trace_ranks=True)
            self.assertEqual(ranks, other["greedy_ranks"])
            self.assertEqual(ordinary["hits"], other["hits"])

    def test_bad_ranks_and_mismatched_paths_fail(self):
        for r in ([], [1] * 8, [True], [0], [151937]):
            with self.assertRaises(ValueError):
                interventions(r)
        block = Block(self.block.ids.clone(), self.base)
        block.ids[0, 0] = 1
        with self.assertRaisesRegex(ValueError, "recursive"):
            rank_path(self.head, block, self.anchor, [1])
        with self.assertRaises(ValueError):
            rank_path(self.head, self.block, self.anchor, [3])

    @unittest.skipUnless(ROOT.is_dir(), "Training archive omits measurements")
    def test_measured_totals_and_supplied_label_bounds(self):
        actual = list(stages(ROOT))
        self.assertEqual(table(actual), (ROOT / "prefix-decay.csv").read_text())
        by = {r["model"]: r for r in actual}
        ref, compact = by["dspark"], by["prefix-2304"]
        self.assertEqual(ref["through_1"] - compact["through_1"], 76)
        self.assertEqual(ref["later"] - compact["later"], 728)
        self.assertEqual(compact["rescue_failed_starts_ceiling"], 1000)
        corrected = list(aligned(ROOT))
        self.assertEqual(table(corrected), (ROOT / "supplied-token.csv").read_text())
        by = {r["model"]: r for r in corrected}
        r = by["prefix-1024"]
        self.assertEqual((r["matches"], r["supply_first"], r["supply_one_error"]), (193, 289, 443))
        self.assertEqual(by["dspark"]["matches"], 835)
