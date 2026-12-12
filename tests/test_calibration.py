import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from training.reuse.best import reference
from training.reuse.calibration import (
    Calibrate,
    FIXED,
    RULES,
    collect,
    evaluate,
    fit,
    follow,
    labels,
    opportunity,
    past,
    policy,
    replay,
    setup,
    source,
    train_rows,
)
from training.reuse.fork import Packed, progress_on_reference
from training.reuse.length_routes import walk

ROOT = Path(__file__).resolve().parents[1] / "measurements/results/qwen3-draft-reuse"


def sample(seed, d=7, n=24):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, 16, 16, generator=g) * 2
    x[:, 0] = x[:, 0, :1].clone().expand(-1, 16, -1)
    y = torch.randint(-1, 16, (n, d), generator=g)
    y[:, 0] = x[:, 0, 0].argmax(-1)
    return setup(dict(scores=x, target=y))


class TestCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_stop_before_reading_any_unverified_label(self):
        # Two side branches. Only the rejected children under row 1 have
        # the whole accepted prefix. The last score row predicts depth 3.
        parent = torch.tensor([[0, 0, 1, 2, 1, 3]])
        depth = torch.tensor([[1, 1, 2, 2, 2, 3]])
        lane = torch.tensor([[2, 3, 1, 0, 5, 4]])
        visible = torch.eye(6, dtype=torch.bool)[None]
        for j, p in enumerate(parent[0].tolist()):
            if p:
                visible[0, j] |= visible[0, p - 1]
        tree = Packed(lane, depth, visible, parent)

        class Observed:
            def __len__(self):
                return 3

            def __getitem__(self, k):
                if k > 1:
                    raise AssertionError("read past correction")
                return (2, 6)[k]

        n, r = follow(tree, 0, Observed(), 6)
        self.assertEqual((n, r), (2, 1))
        z = torch.arange(3 * 16 * 3).float().view(3, 16, 3)
        record = collect(tree, 0, r, n, z)
        self.assertEqual(record.offset.tolist(), [0, 0])
        torch.testing.assert_close(record.feature, z[2, [1, 5]])
        self.assertEqual(follow(tree, 0, Observed(), 1), (1, None))
        self.assertEqual(follow(tree, 0, [2, 1, 4], 8), (4, None))
        self.assertEqual(labels(torch.tensor([1, 2, -1, 5]), 4).tolist(), [1, 2, -1])
        self.assertEqual(labels(torch.tensor([1, -1, -1]), 1).tolist(), [1])

    def test_cached_features_and_absence_controls(self):
        x, y, z = sample(33)
        tree = reference(x.log_softmax(-1), 15)
        history = collect(tree, 0, 0, 1, z[0])
        data = past(history, 7, 15)
        other = past(history, 7, 15, True)
        self.assertTrue(torch.equal(data[..., 3].amax(-1), other[..., 3].amax(-1)))
        self.assertTrue(torch.equal(data[..., :3].sum(0), other[..., :3].sum(0)))
        self.assertEqual(past(None, 7, 15).count_nonzero(), 0)
        for mode in ("current", "available"):
            net = Calibrate(mode)
            net.weights.data.fill_(0.3)
            original = policy(x[1], z[1], history, 15, mode, net)
            history.feature += 2
            torch.testing.assert_close(original, policy(x[1], z[1], history, 15, mode, net))

    def test_fixed_rules_equal_independent_tree_walk(self):
        for d in (7, 11, 15):
            data = sample(5, d=d)
            x, y, z = data
            for width in (15, 31):
                for name, t in FIXED.items():
                    tree = reference((x / t).log_softmax(-1), width)
                    steps = progress_on_reference(tree, y, torch.arange(len(y), 0, -1))
                    n = len(list(walk(steps.tolist())))
                    self.assertEqual(replay(data, width, name)["rounds"], n)
                a = opportunity(data, width)
                self.assertLessEqual(a["same_token_miss"], a["aligned_miss"])
                self.assertLessEqual(a["aligned_miss"], a["available_miss"])
                self.assertLessEqual(a["available_miss"], a["transitions"])

    def test_pilot_keeps_whole_prompts_out(self):
        samples = [sample(k) for k in range(3)]
        folds = [train_rows(s, 15) for s in samples]
        engine = Calibrate("aligned")
        self.assertEqual(sum(p.numel() for p in engine.parameters()), 21)
        model = fit(folds[1:], "aligned")
        x, y, z = samples[0]
        result = policy(x[0], z[0], None, 15, "aligned", model)
        self.assertTrue((result.exp().sum(-1) <= 1.000001).all())
        self.assertTrue(torch.equal(result.argmax(-1), x[0].argmax(-1)))
        with patch("training.reuse.calibration.fit", wraps=fit) as mock:
            rows = list(evaluate(samples, 15, pilot=True))
        self.assertEqual({r["mode"] for r in rows}, set(RULES))
        self.assertEqual(len(rows), len(RULES) * 3)
        for j, call in enumerate(mock.call_args_list):
            held = j // 4
            inputs = call.args[0]
            self.assertEqual(len(inputs), 2)
            for batch, ref in zip(inputs, [v for k, v in enumerate(folds) if k != held]):
                for a, b in zip(batch, ref):
                    torch.testing.assert_close(a, b)
        with self.assertRaises(ValueError):
            list(evaluate(samples, 15))

    def test_transfer_uses_only_the_first_ten_prompts(self):
        data = [sample(j, n=5) for j in range(30)]
        with patch(
            "training.reuse.calibration.fit", side_effect=lambda batches, mode: Calibrate(mode)
        ) as check:
            result = list(evaluate(data, 15))
        self.assertEqual({v["prompt"] for v in result}, set(range(11, 31)))
        self.assertEqual(check.call_count, 4)
        self.assertEqual(len(result), 20 * len(RULES))
        for v, s in zip(check.call_args.args[0], data[:10], strict=True):
            torch.testing.assert_close(v[0], train_rows(s, 15)[0])

    def test_reject_changed_source_and_invalid_class(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "grid-00.pt").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                list(source([Path(tmp)], True))
        x, y, z = sample(1)
        for xbad, ybad in ((x, y + 17), (x, y.float()), (x * torch.nan, y), (x[:, :6], y[:, :6])):
            with self.assertRaises(ValueError):
                setup(dict(scores=xbad, target=ybad))

    @unittest.skipUnless(ROOT.is_dir(), "Measurements absent in training archive")
    def test_saved_baselines_agree_with_original_best_first_search(self):
        with (ROOT / "best-14372847.csv").open() as stream:
            expected = {(v["prompt"], v["nodes"]): int(v["best_rounds"]) for v in csv.DictReader(stream)}
        with (ROOT / "calibration-14371827.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 3 * 2 * len(RULES))
        for row in rows:
            if row["mode"] == "plain":
                self.assertEqual(int(row["rounds"]), expected[row["prompt"], row["nodes"]])
        for size, cost in [("15", [72, 72, 70, 71, 71, 71, 72]), ("31", [70, 67, 66, 67, 67, 68, 68])]:
            block = [r for r in rows if r["nodes"] == size]
            self.assertEqual(
                [sum(int(r["rounds"]) for r in block if r["mode"] == m) for m in RULES], cost
            )
        sub = [r for r in rows if r["nodes"] == "15" and r["mode"] == "plain"]
        self.assertEqual(
            [
                sum(int(r[k]) for r in sub)
                for k in ("transitions", "discarded", "available_miss", "aligned_miss", "same_token_miss")
            ],
            [69, 51, 42, 21, 2],
        )
