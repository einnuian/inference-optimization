from pathlib import Path
import unittest

from training.reuse.length_history import History, learn, sensitivity, simulate
from training.reuse.length_routes import read_paths, table
from training.reuse.side_path import ACTIONS, replay, results

ROOT = Path(__file__).resolve().parents[1] / "measurements/results/qwen3-draft-reuse"


def events(steps):
    rows = []
    for i, n in enumerate(steps):
        side = int(n < 7 and i + n < len(steps))
        rows.append(dict(fresh=n, **{k: side for k in ACTIONS}))
    return rows


class TestSidePath(unittest.TestCase):
    def test_gain_now_can_cost_an_extra_round(self):
        v = events([2, 1, 1, 7, 1, 1, 1, 1, 1, 1])
        v[0]["repair"] = 2
        # The fresh guess fails at position 2. A repaired branch takes us
        # past position 3, where a fresh proposal would have finished.
        v[2]["repair"] = 7
        r = replay(v, "repair")
        self.assertEqual((r["fresh"], r["paired"], r["wins"]), (3, 8, 1))
        self.assertEqual(r["extra_progress"], 1)
        self.assertEqual(replay(v, "copy")["paired"], 3)

    def test_equal_advance_preserves_the_new_fresh_path(self):
        v = events([1, 1, 1, 1, 1, 1])
        v[1]["votes"] = 4
        t = replay(v, "votes")
        self.assertEqual((t["paired"], t["forks"], t["wins"]), (3, 2, 1))
        for index, value in [(1, 5), (5, 1), (2, -1), (0, 0)]:
            bad = [dict(e) for e in v]
            bad[index]["votes"] = value
            with self.assertRaises(ValueError):
                replay(bad, "votes")

    def test_too_long_for_unused_suffix(self):
        v = events([6] + [1] * 9)
        v[0]["copy"] = 3
        with self.assertRaises(ValueError):
            replay(v, "copy")

    @unittest.skipUnless(ROOT.is_dir(), "Training archive omits measurements")
    def test_all_ten_sources(self):
        rows = list(results(ROOT))
        self.assertEqual(table(rows), (ROOT / "side-path-checks.csv").read_text())
        for k, expected in zip(ACTIONS, [(223, 129, 1, 1), (221, 122, 6, 7), (225, 129, 4, 4)]):
            panel = [v for v in rows if v["method"] == k]
            cols = ("starts", "fresh", "eligible", "paired", "forks", "wins", "extra_progress")
            self.assertEqual(
                tuple(sum(v[key] for v in panel) for key in cols), (1064, 224, 131, *expected)
            )


class TestHistory(unittest.TestCase):
    def test_no_observation_beyond_the_cap_or_final_token(self):
        prior = learn([[4, 1, 1, 1]])
        self.assertEqual(prior, [0.75] * 3 + [0.5] * 12)
        policy = History([0.5] * 15, 4)
        policy.add(7, 8)
        self.assertEqual(policy.seen, [5] * 7 + [4] * 8)
        self.assertEqual(policy.hits, [3] * 7 + [2] * 8)
        policy.add(11, 1)
        self.assertEqual(policy.seen, [6] + [5] * 6 + [4] * 8)
        self.assertEqual(policy.hits[0], 3)
        with self.assertRaises(ValueError):
            policy.add(7, 9)

    def test_unknown_early_stop_and_known_generation_limit(self):
        cost = {7: 100, 11: 103, 15: 106}
        h = History([1.0] * 15, 4)
        self.assertEqual(simulate([1], cost, h), 106)
        self.assertEqual(simulate([1], cost, depth=15), 106)
        self.assertEqual(h.choose(8, cost), 7)
        self.assertEqual(h.choose(12, cost), 11)
        self.assertEqual(h.choose(16, cost), 15)
        self.assertEqual(simulate([1] * 127, cost, depth=15), 115 * 106 + 4 * 103 + 8 * 100)
        self.assertEqual(simulate([1] * 127, cost, depth=11), 119 * 103 + 8 * 100)

    @unittest.skipUnless(ROOT.is_dir(), "Training archive omits measurements")
    def test_leave_one_out_sensitivity(self):
        rows = list(sensitivity(read_paths(ROOT / "advances-14370998.csv")))
        self.assertEqual(table(rows), (ROOT / "length-history.csv").read_text())
        self.assertEqual(len(rows), 45)
        (v,) = [r for r in rows if r["prior_weight"] == 4 and r["extra_pct"] == 3]
        self.assertEqual(
            (v["control"], v["baseline"], v["history"], v["wins"], v["losses"]), (11, 20876, 20763, 4, 6)
        )
