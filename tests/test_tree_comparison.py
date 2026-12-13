"""Check paired comparisons across search widths and starting weights."""
from unittest import TestCase

from training.reuse.tree_comparison import checkpoints, compare, verify


def example(panel, n=8):
    return [(i, 7, {name: dict(base=1, chain=2, tree15=3, tree31=4)
                    for name in checkpoints(panel).values()}) for i in range(n)]


def choose(results, method, reference, seed, metric):
    return next(r for r in results if (r["method"], r["reference"], r["seed"], r["metric"])
                == (method, reference, seed, metric))


class TestTreeComparison(TestCase):
    def test_registered_update_names(self):
        self.assertEqual(set(checkpoints("gates").values()), {
            "prefix-256", "prefix-gate-token-64-256", "prefix-gate-context-64-256"})
        self.assertEqual(checkpoints("history")["adapter", 43], "prefix-adapter-64-init43-256")
        self.assertEqual(checkpoints("history")["same-row", 42], "prefix-same-row-64-256")
        self.assertEqual(checkpoints("coverage")["original", 44], "prefix-matched-64-init44-256")
        self.assertEqual(checkpoints("coverage")["dense", 42], "prefix-matched-512-256")

    def test_training_vocabulary_pairs_at_fixed_update(self):
        panel = "shortlist"
        names = checkpoints(panel)
        self.assertEqual(set(names.values()), {
            "prefix-shortlist-original-256", "prefix-shortlist-repeat-256",
            "prefix-shortlist-new-256", "prefix-256", "prefix-matched-512-256", "prefix-2304"})
        data = example(panel)
        for _, _, case in data:
            case[names["new", 42]]["chain"] += 1
            case[names["repeat", 42]]["tree31"] += 1
        records = compare(data, panel, 500)
        self.assertEqual(len(records), 90)
        self.assertEqual(choose(records, "new", "repeat", 42, "chain")["difference"], 1.)
        self.assertEqual(choose(records, "new", "repeat", 42, "tree31")["difference"], -1.)
        self.assertEqual(choose(records, "new", "repeat", 42, "tree31-chain")["difference"], -2.)
        self.assertEqual(choose(records, "earlier-64",
                                "original", 42, "chain")["difference"], 0.)

    def test_density_pairing_removes_a_shared_change_in_coverage(self):
        panel = "density"
        names = checkpoints(panel)
        self.assertEqual(set(names.values()), {
            "prefix-256", "prefix-matched-512-256", "prefix-adapter-64-256",
            "prefix-same-row-64-256", "prefix-adapter-512-256", "prefix-same-row-512-256"})
        data = example(panel)
        for i, _, row in data:
            row[names["same-row-512", 42]]["tree31"] += 1 + i % 2
            row[names["adapter-512", 42]]["tree31"] += i % 2
        records = compare(data, panel, 500)
        self.assertEqual(len(records), 72)
        rec = choose(records, "same-row-gain", "adapter-gain", 42, "tree31")
        self.assertEqual((rec["mean"], rec["reference_mean"]), (1.5, .5))
        self.assertEqual((rec["difference"], rec["low"], rec["high"]), (1, 1, 1))
        self.assertEqual(choose(records, "same-row-512", "same-row-64", 42, "tree31")["difference"], 1.5)
        self.assertEqual(choose(records, "same-row-512", "adapter-512", 42, "tree31")["difference"], 1)
        self.assertFalse(any(r["method"] == "adapter-512" and
                             r["reference"] == "original-64" for r in records))

    def test_reversal_and_difference_in_differences(self):
        data = example("gates")
        for _, _, scores in data:
            scores["prefix-gate-context-64-256"].update(chain=3, tree31=3)
        records = compare(data, "gates", 200)
        self.assertEqual(len(records), 18)
        for what, want in [("chain", 1), ("tree31", -1), ("tree31-chain", -2),
                           ("tree31-tree15", -1)]:
            rec = choose(records, "context", "token", 42, what)
            self.assertEqual((rec["difference"], rec["low"], rec["high"]), (want,)*3)

    def test_opposite_seed_effects_cancel_within_each_draw(self):
        data = example("history")
        keys = checkpoints("history")
        for i, _, scores in data:
            scores[keys["same-row", 43]]["tree31"] += i % 2
            scores[keys["same-row", 44]]["tree31"] -= i % 2
        records = compare(data, "history", 500)
        self.assertEqual(len(records), 72)
        for seed, effect in ((42, 0), (43, .5), (44, -.5), ("mean", 0)):
            r = choose(records, "same-row", "adapter", seed, "tree31")
            self.assertEqual(r["difference"], effect)
            if seed == "mean":
                self.assertEqual((r["groups"], r["low"], r["high"]), (8, 0., 0.))
        self.assertEqual(compare(data, "history", 500), records)

    def test_repeated_windows_and_missing_model_fail(self):
        data = example("coverage")
        with self.assertRaises(ValueError):
            compare(data + data[:1], "coverage")
        data[-1][-1].pop("prefix-256")
        with self.assertRaises(ValueError):
            compare(data, "coverage")

    def test_impossible_lengths_and_inconsistent_widths_fail(self):
        for changes in [dict(chain=8), dict(base=-1), dict(tree15=5), dict(chain=1.5)]:
            data = example("gates")
            data[0][-1]["prefix-256"].update(changes)
            with self.assertRaises(ValueError):
                compare(data, "gates", 150)

    def test_replay_requires_chain_and_base_agreement_per_window(self):
        scores = example("gates")[0][2]
        ref = dict(models={k: dict(hits=2, base_hits=1) for k in scores})
        verify(scores, ref, scores.keys())
        for key in ("hits", "base_hits"):
            ref["models"]["prefix-256"][key] += 1
            with self.assertRaises(ValueError):
                verify(scores, ref, scores.keys())
            ref["models"]["prefix-256"][key] -= 1
