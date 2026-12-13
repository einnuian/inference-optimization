import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from training.reuse.best import reference
from training.candidate_retention import sha_file, write_json
from training.reuse.copy_replay import score, summarize, validate_original
from training.reuse.paired import export
from training.reuse.copy_tree import accepted, allocate, alternatives, frontier, paths, suffix
from training.reuse.fork import progress_on_reference
from training.reuse.grid import label
from training.reuse.mtp_tree import Grid
from training.reuse.readout import lookup


class CopyTree(unittest.TestCase):
    def test_copied_descendants_extend_only_full_paths(self):
        prefix = (1, 2, 3, 4)
        nodes = ((1,), (1, 2), (1, 2, 3), prefix, (8,), (9,), (10,), (11,))
        # A matching phrase in the proposed path is only a query. The
        # continuation has to come from the previous, committed occurrence.
        history = [0, 1, 2, 3, 4, 12, 13, 14, 15, 91]
        actual = frontier(nodes, history, 4)
        self.assertEqual(len(actual), 8)
        self.assertEqual(accepted(actual, prefix+(12, 13, 14, 15)), 8)
        self.assertEqual(actual[:4], nodes[:4])
        self.assertEqual(frontier(nodes, [3, 4, 12], 4), nodes)
        self.assertEqual(frontier(nodes, [1, 2, 3, 4], 4), nodes)
        self.assertEqual(frontier(nodes, history, 5), nodes)
        self.assertEqual(frontier(nodes, history+[1, 2, 3, 4, 55], 4)[4], prefix+(55,))
        self.assertEqual(frontier(nodes, history, 4, extra=1)[5:], nodes[4:7])
        with self.assertRaises(ValueError):
            frontier(nodes, history, 8)

    def test_longest_match_then_earliest_path_wins(self):
        nodes = ((8,), (1,), (1, 2), (1, 2, 3), (8, 2), (8, 2, 3), (9,))
        hist = [99, 8, 2, 3, 4, 1, 2, 3, 5, 99]
        self.assertEqual(frontier(nodes, hist, 3)[3], (8, 2, 3, 4))
        self.assertEqual(frontier(nodes, hist+[0], 3)[3], (1, 2, 3, 5))

    def test_paired_replacements_and_receipt(self):
        variants = {"original": ((2,), (2, 7)), "copy": ((3,), (2,))}
        bad = {**variants, "copy": ((2,),)}
        with self.assertRaises(ValueError):
            score(bad, [3])
        data = []
        for i, truth in enumerate(([2, 7], [3], [3], [4])):
            hits, changed = score(variants, truth)
            d = dict(group=str(i), rare=i == 1, length=len(truth))
            d["15"] = d["31"] = dict(hits=hits, changed=changed)
            data.append(d)
        with TemporaryDirectory() as td:
            root = Path(td)
            write_json(root/"cases.json", data)
            summary = summarize(json.loads((root/"cases.json").read_text()), 100)
            a = next(r for r in summary if r["panel"] == "all" and r["method"] == "copy")
            self.assertEqual((a["gained"], a["lost"], a["replaced"], a["total"]), (2, 1, 4, 3))
            controls = [dict(control="full", method=f"best-{w}-t1", groups=4, total=2, hits_1=1,
                             hits_2=1, hits_3=0, hits_7=0) for w in (15, 31)]
            (root/"tree.csv").write_text(export(controls))
            write_json(root/"checks.json", dict(first=0, prefix=0, base=0))
            write_json(root/"study.json", dict(checkpoint="ck", ranking=True, model="m", features="f",
                       replay="re", sha256=sha_file(root/"tree.csv"), checks=sha_file(root/"checks.json")))
            validate_original(summary, root, "m", "ck", "f", "re")
            a = next(r for r in summary if r["panel"] == "all" and r["method"] == "original")
            a["hits_1"] += 1
            with self.assertRaises(ValueError):
                validate_original(summary, root, "m", "ck", "f", "re")
            with self.assertRaises(ValueError):
                validate_original(summary, root, "m", "ck", "f", "other")

    def test_lookup_uses_only_committed_successors(self):
        for history in [(1,), (2, 4, 3, 2, 5, 2), (0, 5, 0, 5, 0, 5), (8, 0, 8, 1, 8)]:
            n, tail = suffix(history)
            self.assertEqual((n, next(iter(tail), None)), lookup(history))
        self.assertEqual(suffix((8, 0, 8, 1, 8)), (1, (1, 8)))
        self.assertEqual(suffix((2, 3, 6, 9, 2), after=(3, 6)), (3, (9, 2)))
        self.assertEqual(suffix((7, 0, 2), after=(3, 6)), (0, ()))
        with self.assertRaises(ValueError):
            suffix(())

    def test_same_capacity_duplicate_and_prefix_closure(self):
        src = ((2,), (2, 7), (3,), (3, 7), (3, 7, 4))
        self.assertIs(allocate(src, (3, 7)), src)
        self.assertIs(allocate(src, ()), src)
        got = allocate(src, (2, 7, 1, 2))
        self.assertEqual(got, ((2,), (2, 7), (2, 7, 1), (2, 7, 1, 2), (3,)))
        self.assertEqual(accepted(got, [2, 7, 1]), 3)
        self.assertEqual(accepted(got, [3, 7]), 1)
        for old in [((1, 2),), ((1,), (1,))]:
            with self.assertRaises(ValueError):
                allocate(old, ())
        with self.assertRaises(ValueError):
            allocate(src, tuple(range(6)))

    def test_proposed_prefix_reveals_a_longer_match(self):
        src = ((3,), (2,), (3, 6), (8,), (7,), (2, 7), (2, 7, 3))
        sets = alternatives(src, [2, 3, 6, 9, 8, 2, 4, 5, 2])
        self.assertIn((4,), sets["next"])
        self.assertIn((3, 6, 9, 8), sets["branch"])
        self.assertEqual(sets["phrase"], src)
        for nodes in sets.values():
            self.assertEqual(len(nodes), len(src))
            self.assertEqual(len(set(nodes)), len(nodes))
            self.assertEqual(allocate(nodes, ()), nodes)

    def test_reference_scores_and_displacements(self):
        g = torch.Generator().manual_seed(5)
        c = torch.arange(112).reshape(1, 7, 16)
        grid = Grid(c, torch.randn(1, 7, 16, 16, generator=g))
        for w in (15, 31):
            plain = paths(grid, w)
            t = reference(grid.scores.log_softmax(-1), w)
            for truth in [plain[0], plain[-1], (999,), plain[-1]+(888,)]:
                if len(truth) > 7:
                    continue
                labels = label(c[0], list(truth))[None]
                gold = progress_on_reference(t, labels, torch.tensor([len(truth)+1]))
                self.assertEqual(int(gold)-1, accepted(plain, truth))
            sets = alternatives(plain, [123, 999, 123])
            self.assertGreater(accepted(sets["next"], [999]), accepted(plain, [999]))
            self.assertLess(accepted(sets["next"], plain[-1]), len(plain[-1]))
