"""Test the preregistered study design, paths, replay and timing invariants."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from test_temperature import Target, Toy, bridge
from training.reuse.artifacts import digest
from training.reuse.native_panel import make_record
from training.reuse.native_score import draws, pairs, summary
from training.reuse.verified_arms import (BRANCH, FACTORIAL, MATCH, PADDED, SERIAL,
                                         check_ranked_ids, grid_checks, names, spine_graphs)
from training.reuse.verified_panel import branches, counters, plan, prompt_order
from training.reuse.verified_score import agreement, check_paths, validate_row


def data(design, count=2):
    return dict(arms=names(design), count=count, inputs=[[1, 2]]*count, design=design,
                labels=list(map(str, range(count))), cap=3, eos=[11])


def example():
    # The target chooses token 5 over its earlier sibling 4 and then emits EOS.
    return [31, 1, 2, 0, list(range(4, 35)), [5] + [11]*31, [0]*31]


class VerifiedPanel(unittest.TestCase):
    def test_cpu_reference_indexes_copied_candidates(self):
        from training.reuse.best import reference
        grid = torch.randn(1, 15, 16, 16).log_softmax(-1)
        tree = reference(grid, 31)
        candidates = torch.arange(15*16).view(1, 15, 16)
        expected = tree.tokens(candidates)
        # Only the explicit transfer exposes tensor operations on these wrappers.
        check_ranked_ids(NS(cpu=lambda: expected), tree, NS(cpu=lambda: candidates))
        with self.assertRaises(ValueError):
            check_ranked_ids(NS(cpu=lambda: expected+1), tree, NS(cpu=lambda: candidates))
        if torch.cuda.is_available():
            check_ranked_ids(expected.cuda(), tree, candidates.cuda())

    def test_common_exposure_and_factorial(self):
        self.assertEqual([len(names(k)) for k in ("p1", "p2", "p3")], [12, 19, 13])
        self.assertTrue(all("graph-7" in arms for arms in MATCH.values()))
        self.assertIn(BRANCH, MATCH["matched-4608"])
        self.assertEqual(len(FACTORIAL), 6)
        self.assertEqual(len(set(FACTORIAL.values())), 1)
        for design in ("p1", "p2", "p3"):
            d = data(design, 24)
            self.assertEqual(len(set(d["arms"])), len(d["arms"]))
            left = list(prompt_order(d, 0))
            right = list(prompt_order(d, 1))
            for (i, j, a), (u, v, b) in zip(left, reversed(right), strict=True):
                self.assertEqual((i, a), (u, b))
                self.assertEqual(j+v, len(d["arms"])-1)

    def test_mixed_uses_full_cap_and_capacity(self):
        fake = dict(inputs=[[10]*315], warm=[[10]*72]*2, cap=128, paths={"dspine": "test"})
        with patch("training.reuse.verified_panel.requests", return_value=fake), \
                patch("training.reuse.verified_panel.students", return_value=({}, {})):
            d = plan(NS(root=None, study=None), "p1", 30)
            self.assertEqual(d["cap"], 2048)
            self.assertEqual(d["capacity"], 2432)
            self.assertNotIn("dspine", d["paths"])

    @torch.inference_mode()
    def test_check_grids_on_same_prefix(self):
        torch.manual_seed(99)
        target = Target(Toy().eval())
        drafts = spine_graphs((target.model, bridge(target.model)), target, capture=False)
        for k, p in PADDED.items():
            self.assertIs(drafts[k].model, drafts[p].model)
            self.assertEqual(drafts[k].verify_rows, 32)
            self.assertFalse(hasattr(drafts[p], "verify_rows"))
        warm = [(j, torch.randint(0, 40, (1, n))) for j, n in enumerate((24, 49))]
        results = grid_checks(drafts, target, warm)
        self.assertEqual(len(results), 22)
        self.assertIn([1, "graph-tree-best31-d31-first23-flex-shared", 31, 23], results)

    def test_later_sibling_counts_stop_at_output_boundary(self):
        event = example()
        self.assertEqual(branches([event]), dict(later_siblings=1, rounds_with_alternative=1,
                                                 matches_from_alternative=1))
        self.assertEqual(branches([[3, 2, 2, 0, [2, 4, 5], [2, 5, 1, 1], [0, 1, 1]]])["later_siblings"], 1)
        self.assertEqual(branches([[2, 1, 1, 0, [4, 5], [4, 5, 8], [0, 1]]])["later_siblings"], 0)
        self.assertEqual(counters([[31, 18, 19, 0]])["accepted_past15"], 3)
        event[-1][0] = 1
        with self.assertRaises(ValueError):
            branches([event])

    def test_denominator_and_replay(self):
        d = data("p1", 24)
        tree = "matched-4608/"+BRANCH
        d["arms"] = [SERIAL, tree]
        groups = {SERIAL: {}, tree: {}}
        paths = [dict(method=tree, index=i, ids=[2, 5, 11], events=[example()]) for i in range(24)]
        for rep in (0, 1):
            for i, j, k in prompt_order(d, rep):
                serial = k == SERIAL
                rec = make_record(k, rep, i, j, 2. if serial else 1., [2, 5, 11], d,
                                  rounds=2 if serial else 1, accepted=0 if serial else 1,
                                  **counters([] if serial else [example()]))
                validate_row(rec, d, rep, i, j, k)
                groups[k][rep, i] = rec
        self.assertEqual(agreement(groups, d), [])
        self.assertEqual(check_paths(paths, d, groups)[tree]["rounds_with_alternative"], 24)
        totals, metrics = summary(groups, d, lambda i, ids: "wrong" if i%2 else "correct")
        self.assertEqual(totals[1]["gpu_s_per_correct"], 2.)
        compare = pairs(metrics, draws(24), True)[1]
        self.assertEqual((compare["exact_speedup"], compare["saved_per_correct_pct"]), (2., 50.))
        self.assertEqual((compare["exact_low"], compare["exact_high"]), (2., 2.))
        self.assertEqual((compare["saved_low_pct"], compare["saved_high_pct"]), (50., 50.))
        with self.assertRaises(ValueError):
            check_paths(paths[:-1], d, groups)
        groups[tree][1, 0]["ids"] = [2, 6, 11]
        self.assertEqual(agreement(groups, d)[0]["position"], 1)
        with self.assertRaises(ValueError):
            check_paths(paths, d, groups)
        groups[tree][1, 0]["input_digest"] = digest([0])
        with self.assertRaises(ValueError):
            validate_row(groups[tree][1, 0], d, 1, 0, 0, tree)

    def test_padding_changing_trace_fails(self):
        d = data("p2")
        rec = dict(ids=[2, 5, 11], rounds=1, accepted=1, **counters([example()]))
        records = {k: {(r, i): rec.copy() for r in (0, 1) for i in (0, 1)} for k in d["arms"]}
        self.assertEqual(agreement(records, d), [])
        records["dspine/graph-23-padded"][0, 1]["trace"] = digest([])
        self.assertEqual({r["cause"] for r in agreement(records, d)}, {"padding", "repeat-trace"})
