"""Check exact position counts, replay labels and deterministic checkpoint recovery."""
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from training.refresh_warmup import sample_cuts
from training.reuse import revisit, train
from training.reuse.artifacts import digest
from training.reuse.diagnostic import read_compact
from training.reuse.overlap import OverlapDraft
from training.reuse.recipe_runs import signatures
from training.reuse.revisit import CAP, PASSES, RULES, TURNS, exposure, positions, schedule
from training.reuse.supervision import selection
from test_compact import Frozen, TOY


class Revisit(unittest.TestCase):
    def setUp(self):
        self.order = selection(range(18618), TURNS*PASSES)

    def test_original_first_pass_and_identical_row_orders(self):
        plans = [schedule(self.order, arm) for arm in RULES]
        self.assertEqual(len({s.order for s in plans}), 1)
        plan = plans[0]
        self.assertEqual(plan.order[:TURNS], tuple(self.order[:TURNS]))
        for j in range(PASSES):
            off = j*TURNS
            self.assertEqual(sorted(plan.order[off:off+TURNS]), sorted(self.order[:TURNS]))
            if j:
                self.assertNotEqual(plan.order[off:off+TURNS], plan.order[:TURNS])
            for cursor in (off, off+17, off+TURNS-1):
                rank = plan.ranks[cursor]
                self.assertEqual(plan.order[cursor], self.order[rank])
                self.assertEqual(plan.cuts(cursor, 857), sample_cuts(857, CAP, 42, rank))
        for trial in (self.order[::-1], self.order[:-1]):
            with self.assertRaises(ValueError):
                schedule(trial, "fixed")
        for cursor in (-1, TURNS*PASSES):
            with self.assertRaises(ValueError):
                plan.cuts(cursor, 32)

    def test_position_counts_and_partial_windows_across_visits(self):
        for n in (1, 5, 7, 64, 65, 70, 91, 511, 581, 582, 1000, 8191):
            rank = n % TURNS
            original = sample_cuts(n, CAP, 42, rank)
            valid = lambda xs: [min(n-i, 7) for i in xs]
            for rule in RULES:
                seen = set()
                for visit in range(PASSES):
                    cuts = positions(n, rank, visit, rule)
                    if not visit or n <= CAP or rule == "fixed":
                        self.assertEqual(cuts, original)
                    self.assertEqual(len(set(cuts)), min(n, CAP))
                    self.assertTrue(0 <= min(cuts) <= max(cuts) < n)
                    self.assertEqual(valid(cuts), valid(original))
                    self.assertEqual([i for i in cuts if i+7>n], [i for i in original if i+7>n])
                    seen.update(i for i in cuts if i+7<=n)
                    if rule == "cycle":
                        k = sum(i+7 <= n for i in original)
                        self.assertEqual(len(seen), min(max(0, n-6), (visit+1)*k))
        self.assertNotEqual(positions(800, 0, 1, "redraw"), positions(800, 0, 2, "redraw"))

    def test_coverage_counts_the_union_within_each_turn(self):
        sizes = [2, 67, 111, 325, 711, 908, 711]
        for row in exposure(sizes):
            rule, passes = row["rule"], row["passes"]
            cuts = [(i, a) for i, n in enumerate(sizes) for j in range(passes)
                    for a in positions(n, i, j, rule)]
            targets = [(i, y) for i, a in cuts for y in range(a, min(a+7, sizes[i]))]
            self.assertEqual([row[k] for k in ("starts", "labels", "unique_starts", "unique_tokens")],
                             [len(cuts), len(targets), len(set(cuts)), len(set(targets))])
        for opts in ((0, 0, 0, "fixed"), (64, TURNS, 0, "cycle"), (65, 0, PASSES, "cycle"),
                     (77, 2, 0, "unknown")):
            with self.assertRaises(ValueError):
                positions(*opts)

    def test_equal_supervision_at_each_pass(self):
        revisit.check_pass(dict(step=0, rows=0), 8)
        for p in range(1, 10):
            row = dict(step=256*p, rows=p*897637, anchors=p*129260)
            revisit.check_pass(row, 8)
            for field in ("rows", "anchors"):
                with self.assertRaises(ValueError):
                    revisit.check_pass(dict(row, **{field:row[field]-1}), 8)

    def test_recipe_contract(self):
        args = dict(gpu="L40", mode="overlap", anchors=64, sampler="matched", chunk=64,
                    limit=2304, features="panel", revisit="cycle")
        train.validate_recipe(NS(**args))
        for field, value in [("mode","prefix"), ("gpu","cpu"), ("sampler","assistant"),
                             ("chunk",16), ("anchors",512), ("revisit","bad"),
                             ("limit",256), ("features",None)]:
            with self.assertRaises(ValueError):
                train.validate_recipe(NS(**dict(args, **{field:value})))

    def test_replay_keeps_the_rules_separate(self):
        with TemporaryDirectory() as tmp, patch("training.reuse.diagnostic.OverlapDraft",
                                               side_effect=lambda: OverlapDraft(TOY)):
            for rule in RULES:
                visits = schedule(self.order, rule)
                sig = dict(signatures(2304)["overlap-matched-64-2304"],
                           revisit=visits.signature(), order=digest(visits.order))
                ck = Path(tmp)/"last.pt"
                state = dict(model=OverlapDraft(TOY).state_dict(), signature=sig,
                             progress=dict(step=2304, validated=2304))
                torch.save(state, ck)
                self.assertEqual(read_compact(ck)[0], f"overlap-matched-64-{rule}-2304")
                for k, v in [("order", digest(self.order)), ("batch", 16), ("anchors", 128),
                             ("revisit", dict(sig["revisit"], passes=8))]:
                    torch.save(dict(state, signature=dict(sig, **{k:v})), ck)
                    with self.assertRaises(ValueError):
                        read_compact(ck)

    @patch.dict(os.environ, REUSE_COMMIT="f"*40)
    def test_interruption_has_no_effect_on_later_batches(self):
        # A small BF16 model uses one eight-turn update per pass.
        torch.manual_seed(31)
        net = Frozen().bfloat16()
        panel = [([net.emb(torch.tensor([2, 1]))]*2, torch.tensor([7]), torch.tensor([2,6]))]
        rows = [dict(prompt_ids=[4,3], completion_ids=[(i+k)%17 for k in range(87)]) for i in range(8)]
        def tiny_order(_, rule, seed):
            turns = tuple(range(8))*3
            return revisit.Schedule(turns, turns, rule, seed)
        def run(folder, which="cycle"):
            settings = NS(gpu="cpu", mode="overlap", anchors=64, sampler="matched", chunk=64,
                          limit=3, features="panel", revisit=which, out=folder)
            train.train(settings, net, rows, [], dict(slurm="mock"))
        original = train.append
        def interrupt(log, record):
            original(log, record)
            if "train" in record and record["step"] == 1:
                train.request_stop()
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), \
                patch.object(train, "OverlapDraft", side_effect=lambda: OverlapDraft(TOY)), \
                patch.object(train, "selection_panel", return_value=panel), \
                patch.object(train, "schedule", side_effect=tiny_order), \
                patch.object(train, "STOP", False), patch.object(train, "TURNS", 8), \
                patch.object(train, "PASSES", 3), patch.object(revisit, "TURNS", 8):
            direct, resumed = Path(tmp)/"direct", Path(tmp)/"resumed"
            direct.mkdir()
            resumed.mkdir()
            run(direct)
            with patch.object(train, "append", side_effect=interrupt), self.assertRaises(SystemExit) as stop:
                run(resumed)
            self.assertEqual(stop.exception.code, 75)
            train.STOP = False
            with self.assertRaises(RuntimeError):
                run(resumed, "redraw")
            run(resumed)
            a, b = (torch.load(f/"last.pt", weights_only=True, map_location="cpu") for f in (direct, resumed))
            self.assertEqual(a["progress"], b["progress"])
            self.assertEqual(a["progress"]["validated"], 3)
            for k, weight in a["model"].items():
                self.assertTrue(torch.equal(weight, b["model"][k]), k)
