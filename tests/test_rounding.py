"""Check the numerical replay against the original greedy implementation."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from training.reuse.compact import Compact, Config
from training.candidate_retention import sha_file
from training.reuse.diagnostic import DATA_SHA, TARGET, compact_score, replay
from training.reuse.rounding import margin, platform, probe, trace


class RoundingTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng():
            torch.manual_seed(41)
            c = Config(target=16, vocab=24, width=12, heads=3, ffn=16, window=5, rank=4)
            self.model = Compact(c).eval().bfloat16().requires_grad_(False)
            embed = nn.Embedding(c.vocab, c.target).bfloat16()
            head = nn.Linear(c.target, c.vocab, bias=False).bfloat16()
            self.net = SimpleNamespace(get_input_embeddings=lambda: embed,
                                       get_output_embeddings=lambda: head)
            self.frame = dict(memory=[torch.randn(3, c.target).bfloat16() for _ in c.taps],
                              previous=torch.tensor([1, 3, 5]), greedy=[3, 5, 1])

    def test_argmax_tie_and_gap(self):
        x = torch.tensor([3., 3., 2.]).bfloat16()
        self.assertTrue(margin(x, 0)["match"])
        self.assertFalse(margin(x, 1)["match"])
        self.assertEqual(margin(x, 0)["ties"], 2)
        self.assertEqual(margin(x, 2)["gap"], -1.)
        for v, i in [(x, -1), (x, 3), (x[:1], 0), (x*torch.nan, 0)]:
            with self.assertRaises(ValueError):
                margin(v, i)

    def test_replay_keeps_parameters_and_backend(self):
        frame, model, net = self.frame, self.model, self.net
        before = platform()
        params = {k: v.clone() for k, v in model.state_dict().items()}
        observed = compact_score(model, net, frame, torch.eye(24)[:3])["hits"]
        result = probe(model, net, frame, observed)
        self.assertEqual(set(result),
                         {"original", "math_attention", "without_mkldnn", "fp32_from_bf16"})
        self.assertEqual(result["original"], trace(model, net, frame))
        self.assertEqual(len(result["original"]["slots"]), 3)
        self.assertEqual(before, platform())
        for k, v in params.items():
            torch.testing.assert_close(v, model.state_dict()[k], rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "changed"):
            probe(model, net, frame, observed+1)

    def test_following_labels_do_not_affect_proposals(self):
        a = trace(self.model, self.net, self.frame)
        self.frame.update(greedy=[4, 3, 1])
        b = trace(self.model, self.net, self.frame)
        self.assertEqual(a["states_sha256"], b["states_sha256"])
        self.assertEqual(a["slots"][0]["scores_sha256"], b["slots"][0]["scores_sha256"])
        self.assertNotEqual(a["slots"][1]["bias_sha256"], b["slots"][1]["bias_sha256"])
        self.frame.update(greedy=[])
        with self.assertRaises(ValueError):
            trace(self.model, self.net, self.frame)

    def test_verified_panel_replays_before_the_trace(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            labels = root/"predictions.jsonl"
            labels.write_text(json.dumps(dict(id="abc", panel="additional", length=3))+"\n")
            part = root/"part.pt"
            torch.save([dict(id="abc", hidden=torch.ones(3, 16).bfloat16(), **self.frame)], part)
            (root/"complete.json").write_text(json.dumps(dict(teacher=TARGET, data=DATA_SHA,
                sha256=sha_file(labels), features={part.name: sha_file(part)})))
            args = SimpleNamespace(replay=root, trace_ranks=False)
            for window in [None, "abc", "missing"]:
                args.trace_window, args.out = window, root/str(window)
                args.out.mkdir()
                if window == "missing":
                    with self.assertRaisesRegex(ValueError, "identifier missing"):
                        replay(args, self.net, {"checkpoint": self.model})
                else:
                    replay(args, self.net, {"checkpoint": self.model})
            self.assertEqual(sha_file(root/"None/predictions.jsonl"), sha_file(root/"abc/predictions.jsonl"))
            result = json.loads((root/"abc/rounding.json").read_text())
            self.assertEqual(result["window"], "abc")
            self.assertFalse((root/"None/rounding.json").exists())
