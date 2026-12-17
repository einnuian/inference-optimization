from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from training.reuse.length_routes import (
    DEPTHS,
    core_agreement,
    read_paths,
    routes,
    walk,
    isolate,
    schedule,
    summary,
    table,
)


class TestLengthRoutes(unittest.TestCase):
    def test_a_shorter_advance_can_set_up_a_longer_next_round(self):
        c = [1] * 21
        c[0] = 12
        c[8] = 13
        w = routes([1] * 21, c)
        r = schedule(w, 0)
        self.assertEqual(list(walk(w[7])), [0, 8, 16, 17, 18, 19, 20])
        self.assertEqual(r["per_round"], 200)
        self.assertGreater(r["per_answer"], 200)
        # A causal rule cannot choose its first length based on a future start.
        self.assertEqual(r["previous_advance"], 1000)
        self.assertEqual(w[11][0], 12)
        self.assertEqual(w[7][0], 8)

    def test_future_bound_matches_exhaustive_search(self):
        c = [min(16, 23 - j) for j in range(23)]
        c[12] = 4
        c[16] = 2
        widths = routes([1] * len(c), c)
        for extra in (0, 3, 5, 25):
            candidates = []
            for sequence in product(DEPTHS, repeat=6):
                paid = 0
                i = 0
                for d in sequence:
                    i += widths[d][i]
                    paid += 100 + extra * DEPTHS.index(d)
                    if i == len(c):
                        candidates.append(paid)
                        break
                self.assertEqual(i, len(c))
            self.assertEqual(min(candidates), schedule(widths, extra)["per_round"])

    def test_missing_or_impossible_advances(self):
        for a, c in (
            ([], []),
            ([1], [1, 1]),
            ([0], [1]),
            ([1], [2]),
            ([1] * 20, [17] + [1] * 19),
            ([9] + [1] * 12, [1] * 13),
            ([True], [1]),
        ):
            with self.assertRaises(ValueError):
                routes(a, c)
        with self.assertRaises(ValueError):
            list(walk([2]))
        with self.assertRaises(ValueError):
            schedule(routes([1], [1]), -2)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "advances.csv"
            path.write_text("new data")
            with self.assertRaises(ValueError):
                list(read_paths(path))

    def test_same_width_and_cross_width_are_different_tests(self):
        root = Path(__file__).resolve().parents[1] / "measurements/results/qwen3-draft-reuse"
        if not root.is_dir():
            self.skipTest("The training-only bundle omits the published measurement tables")
        groups = list(core_agreement(root))
        full = groups[-3:]
        self.assertEqual([r["core_equal"] for r in full], [3117, 3051, 3060])
        self.assertEqual([r["dense_matches"] for r in full], [3117, 3117, 3117])
        self.assertEqual([r["prompts_changed"] for r in full], [0, 21, 20])
        self.assertEqual([r["checks"] for r in full], [667, 606, 597])
        self.assertEqual((root / "core-agreement.csv").read_text(), table(groups))
        paths = list(read_paths(root / "advances-14370998.csv"))
        effect = [isolate(*v) for v in paths]
        self.assertEqual((root / "length-effect.csv").read_text(), table(effect))
        for k, val in dict(
            starts=1064,
            advance_changes=8,
            visited_changes=3,
            original7=224,
            same_scores7=223,
            same_scores11=203,
            same_scores15=198,
            saved_by_change=1,
            saved_by_length=25,
        ).items():
            self.assertEqual(sum(r[k] for r in effect), val)
        # A separately computed eleven-position pass changed one request.
        self.assertEqual(groups[1]["checks"], 204)
        results = list(summary(paths))
        self.assertEqual((root / "length-switch.csv").read_text(), table(results))
        self.assertEqual(results[0]["per_round"], 19400)
        self.assertEqual(results[3]["previous_advance"], 20816)
        self.assertEqual(results[3]["per_round"], 19529)
        self.assertTrue(
            all(
                r["per_round"] <= min(r["previous_advance"], r["per_answer"])
                and r["per_answer"] <= r["best_fixed"]
                for r in results
            )
        )
