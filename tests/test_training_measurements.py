import unittest
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS

import torch
from training.audit_training_exposure import collect, summarize
from training.training_measurements import native_counts, reserve_round, union_duration
from training.reserve_rollout import Outcome
from training.measure_reserve_candidates import readout, selected_inputs
from training.plan_training_exposure import plan


class MeasurementTests(unittest.TestCase):
    def test_eagle_shift_loses_leading_valid_positions_only_after_prefix_exhausted(self):
        mask = torch.tensor([[0, 0, 1, 1, 1]])
        out = native_counts("eagle3", {"loss_mask": mask}, None, 5)
        self.assertEqual(out["supervised_prediction_rows"], 2 + 2 + 2 + 1 + 0)
        self.assertEqual(out["base_draft_logit_rows"], 25)
        self.assertEqual(out["teacher_logit_rows"], 5)

    def test_block_counts_exclude_padded_anchors_and_invalid_targets(self):
        output = NS(block_keep_mask=torch.tensor([[1, 1, 0, 0]], dtype=torch.bool),
                    eval_mask=torch.tensor([[[1, 1], [1, 0], [0, 0], [0, 0]]], dtype=torch.bool))
        out = native_counts("dspark", {"loss_mask": torch.tensor([[0, 1, 1, 1]])}, output)
        self.assertEqual(out["draft_markov_vocab_rows"], 8)
        self.assertEqual((out["configured_anchor_slots"], out["active_anchors"], out["eligible_anchors"]), (4, 2, 2))
        self.assertEqual((out["supervised_prediction_rows"], out["base_draft_logit_rows"]), (3, 8))

    def test_pe_projections_include_unscored_prefix(self):
        metrics = {f"position_{i}_acc_total": torch.tensor(n) for i, n in enumerate((2, 1, 0))}
        out = native_counts("peagle", {"loss_mask": torch.tensor([[0, 0, 1, 1]])}, metrics, 3)
        self.assertEqual((out["supervised_prediction_rows"], out["base_draft_logit_rows"], out["teacher_logit_rows"]),
                         (3, 5, 4))

    def test_reserve_round_proposal_outcomes_and_alignment(self):
        cfg = NS(active=7, mode="recurrent", full_head=False)
        outcome = Outcome([1, 2], 1, 2, True, False)
        cnt = reserve_round(cfg, 1, 6, 7, 16, 2, 16, outcome)
        self.assertEqual(cnt["prefix_residual_vocab_rows"], 0)
        cfg.prefix_residual = "conditioned"
        corrected = reserve_round(cfg, 1, 6, 7, 16, 2, 16, outcome)
        self.assertEqual((corrected["prefix_residual_vocab_rows"], corrected["base_draft_logit_rows"],
                          corrected["full_correction_vocab_rows"]), (5, 7, 0))
        self.assertEqual((cnt["accepted_proposals"], cnt["unexamined_proposals"], cnt["corrections"],
                          cnt["bonuses"], cnt["teacher_token_rows"]), (1, 4, 1, 0, 7))
        self.assertEqual((cnt["previous_states_aligned"], cnt["previous_reserve_states_entering_active"]), (14, 2))
        cfg.mode = "matched_fresh"
        self.assertEqual(reserve_round(cfg, 1, 6, 7, 16, 2, 16, outcome)["previous_states_aligned"], 0)
        cfg.mode = "always_refresh"
        self.assertEqual(reserve_round(cfg, 1, 6, 7, 7, 1, 7, outcome)["refresh_rounds"], 1)

    def test_full_accept_bonus_and_terminal_cap(self):
        cfg = NS(active=7, mode="recurrent", full_head=False)
        for outcome, bonus in [(Outcome([1, 2, 3], 2, 2, False, False), 1),
                               (Outcome([1, 2], 2, 2, False, True), 0)]:
            c = reserve_round(cfg, 0, 2, 2, 0, 0, 16, outcome)
            self.assertEqual((c["bonuses"], c["corrections"], c["unexamined_proposals"]), (bonus, 0, 0))

    def test_interval_union_and_weighted_inference_readout(self):
        self.assertEqual(union_duration([(7, 9), (1, 3), (2, 5), (1.5, 2)]), 6)
        records = [{"work": {"emitted_tokens": 8, "accepted_proposals": 7, "proposed_tokens": 7,
                             "reached_proposals": 7}, "cycle_seconds": 1, "total_seconds": 2,
                    "accepted": [7], "reached": [7], "widths": [7]},
                   {"work": {"emitted_tokens": 1, "accepted_proposals": 0, "proposed_tokens": 7,
                             "reached_proposals": 1}, "cycle_seconds": 2, "total_seconds": 4,
                    "accepted": [0], "reached": [1], "widths": [7]}]
        stats = readout(records)
        self.assertEqual(stats["committed_tokens_per_cycle_second"], 3)
        self.assertEqual(stats["accepted_per_proposed"], .5)
        self.assertEqual(stats["accepted_per_reached_by_position"][1], .5)

    def test_matched_selection_and_schedule(self):
        rows = [{"id": f"r{i}", "group_id": "g", "prompt_ids": [1, 2], "completion_ids": list(range(10))} for i in range(9)]
        self.assertEqual(list(selected_inputs(rows, 42, 2)), list(selected_inputs(rows, 42, None))[:2])
        result = plan(23, 4, 10, 1)
        self.assertEqual((result["optimizer_steps_each_method"], result["turn_exposures_each_method"],
                          result["b_joint_steps"], result["native_omitted_per_shuffled_epoch"]), (50, 200, 45, 3))

    def test_replayed_steps_and_independent_exposure_milestones(self):
        def receipt(step, rows, teacher):
            return {"step": step, "training_work": {"supervised_prediction_rows": rows,
                    "turn_exposures": 1, "teacher_token_rows": teacher},
                    "gpu_training_timing": [{"training_step_wall_seconds": 1., "kernel_busy_seconds": None}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "work.jsonl"
            path.write_text("".join(json.dumps(item) + "\n" for item in (
                receipt(1, 100, 200), receipt(1, 2, 8), receipt(2, 6, 1), receipt(3, 8, 3))))
            records, attempts = collect(path, 2)
            out = summarize(records, {"supervised_prediction_rows": 5, "teacher_token_rows": 5})
            self.assertEqual(attempts, 3)
            self.assertEqual(out["totals"]["supervised_prediction_rows"], 8)
            self.assertEqual(out["matched_milestones"]["supervised_prediction_rows"]["first_step_at_or_above"], 2)
            self.assertEqual(out["matched_milestones"]["teacher_token_rows"]["first_step_at_or_above"], 1)
