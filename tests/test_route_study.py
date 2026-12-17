"""Check blinded selection, matched trajectories and the zero-call edge case."""
from dataclasses import replace
import tempfile
from pathlib import Path
import unittest

import torch

from training.reuse.artifacts import read
from training.reuse.full_grid import grid, truncate
from training.reuse.route_study import (Input, RULES, POLICIES, analyze, checked_grid,
                                        choose_ranking, folds, limits, save, trial)


def specimen(i, n=16, d=7, cap=128):
    g = torch.Generator().manual_seed(i)
    ids = torch.arange(16).expand(n, d, 16)
    scores = torch.randn(n, d, 16, 16, generator=g)
    a = torch.randint(16, (n+1,), generator=g).tolist()
    table = grid(ids, scores, a, d) if n else {}
    return Input(i, str(i%4), limits(table, cap), table)


class RouteStudy(unittest.TestCase):
    def test_rebuild_and_rolling_checks(self):
        ids = torch.arange(16).expand(143, 7, 16)
        answer = [2]*144
        values = torch.zeros(143, 7, 16, 16)
        values[..., 2] = 10.
        t = grid(ids, values, answer, 7)
        self.assertEqual(limits(checked_grid(t, answer, 7), 2048)["chain"], 18)
        self.assertEqual(limits(truncate(t, 128), 128)["chain"], 16)
        self.assertEqual(checked_grid({}, [2], 7), {})
        with self.assertRaises(ValueError):
            limits(t, 128)
        with self.assertRaises(ValueError):
            checked_grid(t, answer[:-1]+[13], 7)
        with self.assertRaises(ValueError):
            checked_grid(t, [2], 7)

    def test_training_selection_and_isolation(self):
        data = [specimen(i) for i in range(6)]
        tied = [replace(v, limits=dict.fromkeys(RULES, 20)) for v in data]
        self.assertEqual(choose_ranking(tied), RULES[0])
        tied[0].limits["half"] = 17
        self.assertEqual(choose_ranking(tied), "half")
        with self.assertRaises(ValueError):
            list(trial(data, data[2:], 128))
        with self.assertRaises(ValueError):
            choose_ranking(data + data)
        with self.assertRaises(ValueError):
            list(folds(data))

    def test_holds_out_quartiles(self):
        first = specimen(0)
        data = [replace(first, key=i, stratum=str(i%4)) for i in range(24)]
        seen = []
        for a, b in folds(data):
            self.assertEqual(len(a), 18)
            self.assertFalse({x.stratum for x in a} & {x.stratum for x in b})
            seen += [x.key for x in b]
        self.assertEqual(sorted(seen), list(range(24)))

    def test_split_retains_zero_case_and_reuses_identical_prompts(self):
        train = [specimen(i, 24) for i in range(17)]
        valid = [specimen(i) for i in range(17, 23)]+[specimen(23, 0)]
        records = analyze("compact", 128, train+valid, split=(train, valid))
        all_rows, rows, bounds = records
        self.assertEqual(len(bounds), len(valid))
        self.assertEqual(len(all_rows), len(valid)*len(POLICIES)*len(RULES))
        zero = [r for r in all_rows if r["prompt"] == "23"]
        self.assertEqual(len(zero), len(POLICIES)*len(RULES))
        self.assertTrue(all(r["calls"] == 0 and r["starts"] == 0 for r in zero))
        self.assertEqual(len(rows), (1+len(RULES))*len(POLICIES))
        self.assertEqual({r["ranking"] for r in all_rows if r["selected"]}, {choose_ranking(train)})
        for r in rows:
            self.assertEqual(r["calls"], r["baseline"]-r["saved_calls"]+r["extra_calls"])
            self.assertEqual(r["length_wins"]+r["length_losses"]+r["length_ties"], len(valid))
        with tempfile.TemporaryDirectory() as folder:
            save(Path(folder), [records], {})
            self.assertEqual(read(Path(folder)/"complete.json")["files"]["limits.csv"]["count"], 7)
