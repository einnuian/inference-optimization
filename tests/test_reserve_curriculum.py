from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_reserve_b import small, Target
from training.refresh_warmup import clean_windows, promotion_example, promotion_loss
from training.reserve_b import ReserveB
from training.reserve_curriculum import assign_turns, fixed_clean_metrics, mixed_update
from training.reserve_teacher import QwenBranchTeacher


class Rows:
    def __init__(self, short=False):
        self.short = short

    def row_for(self, cursor):
        length = 2 if self.short else 18 + cursor % 2
        return {"id": str(cursor), "prompt_ids": [2, 3],
                "completion_ids": [1 + (i + cursor) % 19 for i in range(length)]}

    def anchor(self, cursor):
        row = self.row_for(cursor)
        return row["prompt_ids"], row["id"], 0


class CurriculumTests(unittest.TestCase):
    def test_balanced_schedule_survives_resume(self):
        cursors = list(range(128, 192))
        for stage, groups in (("mixed_a", (32, 16, 8)), ("mixed_b", (16, 16, 16))):
            assignments = assign_turns(cursors, stage, 42)
            self.assertEqual(assignments, assign_turns(cursors, stage, 42))
            self.assertEqual([c for c, _ in assignments], cursors)
            clean, promotion, per_law = groups
            self.assertEqual(Counter(s for _, s in assignments),
                             {"clean": clean, "promotion": promotion, "greedy": per_law, "stochastic": per_law})
        with self.assertRaises(ValueError):
            assign_turns(range(7), "mixed_a", 42)

    def test_streamed_gradient_matches_weighted_row_means(self):
        # Source-specific losses and unequal row counts expose turn averaging and double normalization.
        model = torch.nn.Linear(1, 1, bias=False).double()
        model.weight.data.fill_(.75)
        model.c = SimpleNamespace(active=7, states=16, full_head=False, mode="recurrent", prefix_residual="none")
        rows = Rows()
        teacher = SimpleNamespace(device=torch.device("cpu"))
        # The source-specific optimum differs from turn to turn.
        def loss(cursor, kind):
            return (model.weight.squeeze() - (cursor + kind)).square()

        def clean_plan(row, *args, **kwargs):
            return [(0, [1] * (1 + int(row["id"]) % 3))]

        def clean_turn(model, teacher, row, *, windows, gradient_scale, **kwargs):
            count = len(windows[0][1])
            summed = count * loss(int(row["id"]), 2)
            (summed * gradient_scale).backward()
            return float(summed.detach()), Counter(supervised_prediction_rows=count), []

        def prom_plan(row, *args, **kwargs):
            cursor = int(row["id"])
            return [cursor] * 12, 0, 7, 1 + cursor % 2

        def promotion(model, teacher, example, temperature):
            count = example[3]
            return count * loss(example[0][0], 4), torch.ones(count, dtype=torch.bool)

        def authentic(model, teacher, prompt, *, generator, **kwargs):
            cursor = generator.initial_seed() - 42
            count = 1 + cursor % 4
            return SimpleNamespace(loss=loss(cursor, 1), loss_rows=count, widths=[count],
                                   accepted=[0], reached=[1], emitted=[0], queries=[16],
                                   work=Counter(supervised_prediction_rows=count))

        with patch("training.reserve_curriculum.clean_windows", clean_plan), \
             patch("training.reserve_curriculum.distill_turn", clean_turn), \
             patch("training.reserve_curriculum.promotion_example", prom_plan), \
             patch("training.reserve_curriculum.promotion_loss", promotion), \
             patch("training.reserve_curriculum.train_cycle", authentic):
            objective, count, work, traces, terms = mixed_update(
                model, teacher, rows, range(8), stage="mixed_a", seed=42,
                eos=(), temperature=1., max_new_tokens=16, stop=[False])
        numerators, denominators = Counter(), Counter()
        for cursor, source in assign_turns(range(8), "mixed_a", 42):
            if source == "clean":
                n, kind = 1 + cursor % 3, 2
            elif source == "promotion":
                n, kind = 1 + cursor % 2, 4
            else:
                source, n, kind = "authentic", 1 + cursor % 4, 1
            numerators[source] += n * loss(cursor, kind)
            denominators[source] += n
        expected = sum(weight * numerators[source] / denominators[source]
                       for source, weight in (("authentic", .25), ("clean", .5), ("promotion", .25)))
        self.assertAlmostEqual(objective, float(expected.detach()), places=10)
        expected_grad, = torch.autograd.grad(expected, model.weight)
        torch.testing.assert_close(model.weight.grad, expected_grad, atol=1e-12, rtol=0)
        self.assertEqual(count, sum(denominators.values()))
        self.assertEqual(work["supervised_prediction_rows"], count)
        self.assertEqual([r["cursor"] for r in traces], list(range(8)))
        self.assertEqual(terms["sources"]["promotion"]["rows"], denominators["promotion"])

    def test_real_promotion_and_short_turn_fallback(self):
        torch.manual_seed(21)
        config = replace(small(), prefix_residual="conditioned")
        draft = ReserveB(config)
        target = Target(config)
        teacher = QwenBranchTeacher(target, config)
        settings = dict(stage="mixed_b", seed=42, eos=(), temperature=1., max_new_tokens=12,
                        stop=[False], refresh_anchors=2)
        for short in (False, True):
            draft.zero_grad(set_to_none=True)
            objective, count, work, traces, terms = mixed_update(draft, teacher, Rows(short), range(8), **settings)
            self.assertGreater(objective, 0.)
            self.assertEqual(work["turn_exposures"], 8)
            self.assertEqual(work["supervised_prediction_rows"], count)
            self.assertIsNone(teacher.cache)
            self.assertTrue(all(p.grad is None for p in target.parameters()))
            self.assertGreater(float(draft.recurrent.q.weight.grad.norm()), 0.)
            self.assertGreater(float(draft.refresh[0].q.weight.grad.norm()), 0.)
            if short:
                self.assertEqual(terms["promotion_fallback_turns"], 2)
                self.assertEqual(terms["sources"]["clean"]["weight"], .5)
                self.assertEqual(terms["sources"]["promotion"]["rows"], 0)
            else:
                self.assertEqual(terms["sources"]["promotion"]["turns"], 2)
                for trace in traces:
                    if trace["source"] == "promotion":
                        self.assertEqual(trace["work"]["prefix_residual_vocab_rows"], trace["supervised_rows"] - 1)
                positions = terms["promoted_old_positions_zero_based"]
                self.assertEqual(sum(positions.values()), terms["sources"]["promotion"]["rows"])
                self.assertGreaterEqual(min(positions), config.active)
        settings["stop"] = [True]
        self.assertIsNone(mixed_update(draft, teacher, Rows(), range(8), **settings))

    def test_seven_state_control_receives_the_same_clean_successor_labels(self):
        row = Rows().row_for(4)
        wide = small()
        narrow = replace(wide, states=wide.active)
        for cursor in range(12):
            args = (42, cursor, (), 16)
            expected = promotion_example(row, wide, *args, sample=False)
            self.assertIsNotNone(expected)
            self.assertEqual(promotion_example(row, narrow, *args, sample=False), expected)
        draft = ReserveB(narrow)
        teacher = QwenBranchTeacher(Target(narrow), narrow)
        _, _, _, _, terms = mixed_update(draft, teacher, Rows(), range(8), stage="mixed_a", seed=42,
                                         eos=(), temperature=1., max_new_tokens=10,
                                         stop=[False], refresh_anchors=1)
        self.assertGreater(terms["sources"]["promotion"]["rows"], 0)
        self.assertEqual(terms["promoted_old_positions_zero_based"], {})

    def test_fixed_windows_share_one_prefill_and_match_independent_prefix_scores(self):
        torch.manual_seed(9)
        config = replace(small(), prefix_residual="conditioned")
        draft = ReserveB(config)
        with torch.no_grad():
            draft.head.prefix_residual.output.weight.normal_()
        target = Target(config)
        teacher = QwenBranchTeacher(target, config)
        row = Rows().row_for(3)
        row["completion_ids"] += [24, 2, 1, 5]
        settings = dict(seed=5, cursor=9, anchors=8, eos={24}, max_new_tokens=7)
        example = promotion_example(row, config, 5, 9, {24}, 7, sample=False)
        observed, extra = fixed_clean_metrics(draft, teacher, row, temperature=.75, promotion=example, **settings)
        trimmed = row["completion_ids"][:-3]
        tokens = row["prompt_ids"] + trimmed
        self.assertEqual(target.model.calls, [tokens])
        self.assertIsNone(teacher.cache)
        with torch.no_grad():
            expected_extra = promotion_loss(draft, teacher, example, .75)
            torch.testing.assert_close(extra[0], expected_extra[0])
            torch.testing.assert_close(extra[1], expected_extra[1])
            expected = {}
            for cut, forced in clean_windows({"completion_ids": trimmed}, config.active, **settings):
                end = len(row["prompt_ids"]) + cut
                anchor, pos = teacher.begin(tokens[:end])
                bank, _ = draft(teacher, anchor, pos, 0)
                q = draft.head.forced_logits(bank[:len(forced)], anchor, forced, embed_tokens=teacher.embed)
                p = teacher.verify(anchor, torch.tensor(forced))[:len(forced)]
                teacher.finish()
                for j, previous in enumerate([anchor, *forced[:-1]]):
                    logp = (p[j] / .75).log_softmax(-1)
                    tally = expected.setdefault(j + 1, Counter())
                    tally.update(count=1, matches=int(q[j].argmax() == p[j].argmax()),
                                 draft_repeats=int(q[j].argmax() == previous),
                                 target_repeats=int(p[j].argmax() == previous))
                    tally["kl_sum"] += float((logp.exp() * (logp - q[j].log_softmax(-1))).sum())
        self.assertEqual(observed.keys(), expected.keys())
        for slot, values in observed.items():
            for key, value in values.items():
                self.assertAlmostEqual(value, expected[slot][key], places=5)


if __name__ == "__main__":
    unittest.main()
