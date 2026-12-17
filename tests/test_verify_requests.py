import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from training.reuse.grouped_qwen import CacheQwen, FusedQwen, GroupedQwen
from training.reuse.tree import TreeQwen
from training.reuse.verify_requests import METHODS, POLICIES, PAIRS, plan, summarize


class RequestTests(unittest.TestCase):
    def test_only_change_the_registered_operations(self):
        self.assertIs(CacheQwen.project_attention, TreeQwen.project_attention)
        self.assertIs(CacheQwen.gate_up, TreeQwen.gate_up)
        self.assertIs(FusedQwen.project_attention, GroupedQwen.project_attention)
        self.assertIs(FusedQwen.gate_up, GroupedQwen.gate_up)
        self.assertIs(FusedQwen.attention_input, CacheQwen.attention_input)
        a = NS(q_proj="q", k_proj="k", v_proj="v")
        def call(model):
            return model.attention_input(0, a, 10, 0, 0, 0, None, None)
        for cls in (CacheQwen, FusedQwen):
            model = object.__new__(cls)
            model.bank = {0: (11, 12)}
            model.uniform_norm = True
            model.linear = lambda x, matrix: (x, matrix)
            def project(x, *layers):
                return tuple((x, layer) for layer in layers)
            def cache(*args):
                return args[:3]
            with patch.dict(sys.modules, {"training.reuse.rotate_cache": NS(cache=cache)}), \
                    patch("training.reuse.grouped_qwen.projected", side_effect=project):
                self.assertEqual(call(model), ((10, "q"), (10, "k"), (10, "v")))
                model.uniform_norm = False
                with self.assertRaises(ValueError):
                    call(model)

    def test_plan_contains_every_cell_in_both_directions(self):
        labels = list("abcdefghij")
        schedule = list(plan(labels))
        n = len(schedule)//2
        self.assertEqual(n, len(METHODS)*len(labels))
        self.assertEqual([a[1:] for a in schedule[:n]], [b[1:] for b in reversed(schedule[n:])])
        for i, label in enumerate(labels):
            order = schedule[i*len(METHODS):(i+1)*len(METHODS)]
            self.assertEqual(set(order), {(0, label, s, p) for s, p in METHODS})

    def test_enforce_identical_outputs_counts_and_paths(self):
        labels = list("abcdefghij")
        rows = [dict(prompt=k, repeat=r, scheme=s, policy=p, length=5, output=k, stopped=True,
                     seconds=1. if s=="original" else .9, trace=p, rounds=4 if p=="serial" else 1,
                     accepted=0 if p=="serial" else 3) for r, k, s, p in plan(labels)]
        totals, comparisons = summarize(rows, labels)
        self.assertEqual(len(totals), len(METHODS))
        self.assertEqual(len(comparisons), len(POLICIES)*len(PAIRS))
        self.assertEqual(totals[0]["tokens"], 100)
        for r in comparisons:
            if r["control"] == "original":
                self.assertAlmostEqual(r["saved_pct"], 10)
                self.assertAlmostEqual(r["leave_one_out_min"], 10)
                self.assertEqual(r["faster"], 10)
        for mutate in (dict(output="changed"), dict(rounds=-1), dict(accepted=8),
                       dict(seconds=float("nan")), dict(trace="other"), dict(stopped=False)):
            with self.assertRaises(ValueError):
                summarize([rows[0] | mutate]+rows[1:], labels)
        with self.assertRaises(ValueError):
            summarize(rows[:-1], labels)
        with self.assertRaises(ValueError):
            summarize(rows[::-1], labels)
