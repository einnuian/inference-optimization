"""Check the difference between current progress and later group work."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, mock

import torch

from training.reuse import quartet_width, row_transfer as t, row_transfer_report as report
from training.reuse.quartet_width import Answer
from training.reuse.refill_effect import records


def answer(key, n, edits=None, mass=0.):
    rows = [[1]*8 for _ in range(n)]
    for i, (a, b, c) in (edits or {}).items():
        rows[i] = [a, a, b, b, c, c, c, c]
    return Answer(key, [[1.] + [mass]*7 for _ in rows], rows, 0)


class TestRowTransfer(TestCase):
    def test_positive_tokens_can_add_two_rounds(self):
        # The wider tree skips the prefix where a four-token step ends the answer.
        receiver = answer(1, 5, {0: (1, 1, 2), 1: (4, 4, 4)}, mass=.5)
        group = [answer(0, 2), receiver, answer(2, 0), answer(3, 0)]
        e = t.study(group).effects[0]
        self.assertEqual((e.tokens, e.rounds, e.active), (1, -2, -2))
        result = report.aggregate([group])
        self.assertEqual(result["tokens_by_rounds"][2][0], 1)
        self.assertEqual(result["single"]["mass"]["rounds"], 4)
        self.assertEqual(result["single"]["oracle_rounds"]["edits"], 0)
        self.assertEqual(result["at_baseline_states"]["oracle_tokens"]["more_rounds"], 1)
        self.assertEqual(result["at_baseline_states"]["oracle_tokens"]["below_best"], 1)

    def test_zero_token_gain_can_save_a_round_or_disappear_in_the_tail(self):
        donor = answer(0, 3, {0: (1, 2, 2), 1: (2, 2, 2)})
        receiver = answer(1, 4, {0: (1, 1, 2)})
        group = [donor, receiver, answer(2, 0), answer(3, 0)]
        e = t.study(group).effects[0]
        self.assertEqual((e.tokens, e.rounds, e.active), (0, 1, 1))
        group[2] = answer(2, 5)
        e = t.study(group).effects[0]
        self.assertEqual((e.tokens, e.rounds, e.active), (0, 0, 1))
        result = report.aggregate([group])
        self.assertGreater(result["hidden_finish"], 0)
        self.assertGreater(result["offset_only"], 0)
        self.assertEqual(result["single"]["oracle_rounds"]["edits"], 0)
        self.assertEqual(result["single"]["oracle_active"]["rows"], 10*32)

    def test_one_edit_and_repeated_edits_use_separate_routes(self):
        receiver = answer(1, 5, {i: (1, 1, 2) for i in range(4)}, mass=.5)
        group = [answer(0, 3), receiver, answer(2, 0), answer(3, 0)]
        result = report.aggregate([group])
        self.assertEqual(result["eligible"], 3)
        self.assertEqual(result["at_baseline_states"]["mass"]["fewer_rounds"], 3)
        self.assertEqual(result["single"]["oracle_rounds"]["rounds"], 4)
        self.assertEqual(result["single"]["mass"]["rounds"], 4)
        self.assertEqual(result["single"]["uniform_first"]["rounds"], 4.5)
        self.assertEqual(result["repeated"]["mass"],
                         dict(rounds=3, active=6, edits=3, rows=192, saved_by_group=[2]))
        self.assertEqual(result["relaxed_floor"], dict(rounds=3, active=6))

    def test_trigger_time_and_pair_selection(self):
        donor = answer(0, 3)
        receiver = answer(1, 4, {1: (1, 1, 2)}, mass=.5)
        receiver.gain[0] = donor.gain[0]
        group = [donor, receiver, answer(2, 0), answer(3, 0)]
        rows = report.aggregate([group])["single"]
        self.assertEqual(rows["uniform_first"]["rounds"], 4)
        self.assertEqual(rows["uniform_at_mass"]["rounds"], 3.5)
        self.assertEqual(rows["mass"]["rounds"], 3)

    def test_visible_scores_and_ties(self):
        gain = {i: [1.]*8 for i in (2, 1, 0)}
        for name in t.RULES:
            self.assertIsNone(t.choose(name, {0: 1, 1: 1, 2: 1}, gain))
        emitted = {0: 10, 1: 1, 2: 10}
        self.assertIsNone(t.choose("mass", emitted, gain))
        self.assertEqual(t.choose("lag", emitted, gain), (0, 1))
        self.assertEqual(t.choose("history", emitted, gain), (0, 1))
        gain[1] = [1.] + [.01]*7
        self.assertEqual(t.choose("lag", emitted, gain), (0, 1))
        self.assertEqual(t.choose("history", emitted, gain), (1, 0))
        # Different future targets and lengths must leave the first inputs unchanged.
        with mock.patch.object(t, "choose", wraps=t.choose) as watch:
            first = []
            for n in (2, 6):
                group = [answer(0, 4), answer(1, n, {0: (1, 1, n)}, .5),
                         answer(2, 0), answer(3, 0)]
                t.rollout(group, "mass")
                first.append(watch.call_args_list[0])
                watch.reset_mock()
            self.assertEqual(*first)

    def test_empty_invalid_and_unreachable_rows(self):
        group = [answer(i, 0) for i in range(4)]
        self.assertEqual(t.study(group).effects, ())
        self.assertEqual(report.aggregate([group])["keep"]["rounds"], 0)
        with self.assertRaises(ValueError):
            report.aggregate([group, group])
        with self.assertRaises(ValueError):
            t.study([group[0]]*4)
        with self.assertRaises(ValueError):
            t.choose("future", {}, {})
        for row in ((1, 2, 1), (0, 1, 1), (1, 1, 3)):
            group[0] = answer(0, 3, {0: (2, 2, 2), 1: row})
            with self.assertRaises(ValueError):
                t.study(group)
        group[0] = answer(0, 1, mass=float("nan"))
        with self.assertRaises(ValueError):
            t.study(group)

    def test_independent_width_48_check(self):
        table = dict(scores=torch.zeros(4, 7, 16, 16), target=torch.zeros(4, 7, dtype=torch.long))
        item = SimpleNamespace(key=0, table=table, limits={})
        original = quartet_width.progress_on_reference

        def corrupt(tree, target, remaining):
            result = original(tree, target, remaining)
            if tree.parent.shape[1] == 47:
                result[0] = 0
            return result

        with mock.patch.object(quartet_width, "progress_on_reference", side_effect=corrupt):
            with self.assertRaisesRegex(ValueError, "Width truncation"):
                quartet_width.compile_answer(item)

    def test_source_and_scope_of_drift(self):
        env = {k: k for k in ("protocol", "study", "release", "spine", "compact")}
        route = dict(differences=dict(advances=1), same_route=False, calls=4, table_calls=3)
        audit = {i: dict(teacher_changes=int(i == 7), tokens=20, routes=dict.fromkeys(report.RULES, route))
                 for i in range(24)}
        source = dict(audit=audit, parts=[dict(environment=env)])
        summary = report.provenance(source)
        self.assertEqual(summary["teacher_changes"], 1)
        self.assertEqual(summary["changes_by_key"][7], 1)
        self.assertEqual(summary["dspine_full_width32_live"]["original"],
                         dict(calls=96, table_calls=72, changed_routes=24, differences=dict(advances=24)))
        self.assertEqual(summary["source_sha256"], report.digest(source))
        argv = ["check", "--root", ".", "--study", ".", "--reference", ".", "--grids", "."]
        with mock.patch("sys.argv", argv), mock.patch.object(report, "sha_file", return_value="changed"):
            with self.assertRaisesRegex(ValueError, "Changed math grid receipt"):
                report.main()

    def test_published_fixed32_clocks(self):
        root = Path(__file__).resolve().parents[1]/"measurements/results/qwen3-draft-reuse"
        rows = list(records(root, "quartets-math-14457102.csv"))
        for model, cap in report.PUBLISHED:
            base = [r for r in rows if (r["model"], r["horizon"], r["schedule"]) ==
                    (model, cap, "fixed32")]
            items = [answer(4*r["group"]+i, r[f"finish_{i}"]) for r in base for i in range(4)]
            # Preserve only the published clocks. No private labels enter this fixture.
            with mock.patch.object(report, "compile_answer", side_effect=lambda x: x.answer):
                inputs = [SimpleNamespace(key=x.key, stratum=str(x.key%4), answer=x) for x in items]
                result = report.screen(model, cap, inputs[::-1])
                self.assertEqual(result["live"], {k: sum(r[f"live_{k}"] for r in base)
                                                  for k in range(1, 5)})
                self.assertEqual(result["advance_changed"], 0)
                for counts in result["at_baseline_states"].values():
                    self.assertEqual(counts["below_best"], 0)
                    self.assertEqual(counts["tied_best"], result["eligible"])
                with self.assertRaises(ValueError):
                    report.screen(model, cap, inputs[:-1])
