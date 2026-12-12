from types import SimpleNamespace as NS
import unittest

import torch
from torch import nn

from test_graphdraft import Toy
from training.reuse.controlled import require_ordered_verifier
from training.reuse.graphdraft import prepare, pattern_for
from training.reuse.joint import check_adapters
from training.reuse.summarize import check
from training.reuse.temperature import SETTINGS, check_scores, groups, validate_checks


class Target:
    def __init__(self, model):
        self.model = model
        self.all_pos = torch.arange(96)
        self.capacity = 96

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.model.head

    def make_cache(self):
        return None

    def __call__(self, prompt, *args, **kwargs):
        h = self.model.embed_tokens(prompt)
        return NS(logits=self.model.head(h), hidden_states=(h, h.cos(), h + 1, h.sin()))


def bridge(net):
    def write(x, noise, i):
        t = x[0]
        return x, (t, t.square().mean(-1).sqrt(), t[:, :9])

    return NS(
        write_layer=write,
        norm=net.norm.weight,
        head=net.head.weight,
        tg=torch.randn(41, 3),
        tsv=torch.randn(41, 6),
        bias=torch.randn(3),
    )


def build():
    methods = {}
    for key, policies in groups():
        if key not in ("dspine", "dspark"):
            continue
        model = Toy().eval()
        target = Target(model)
        if key == "dspark":
            emb = nn.Embedding(41, 8)
            w = nn.Linear(8, 41, bias=False)
            model.markov_head = NS(
                markov_head_type="vanilla",
                markov_w1=emb,
                markov_w2=w,
                compute_step_bias=lambda prev, state: w(emb(prev)),
            )
            weights = model
        else:
            weights = model, bridge(model)
        graphs = prepare(weights, key, policies, target, capture=False)
        methods.update({(key, k): (target, v) for k, v in graphs.items()})
    return methods


class TestTemperature(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1263)
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.threads)

    @torch.inference_mode()
    def test_complete_graph_preserves_scores_and_checks_search(self):
        methods = build()
        warm = [("short", torch.randint(39, (1, 5))), ("long", torch.randint(39, (1, 38)))]
        receipts = check_scores(methods, warm)
        self.assertEqual(len(receipts), 36)
        info = dict(groups=groups(), interleaved=True, tree_temperature=[1.0, 1.5, 2.0])
        receipt = dict(interleaved=True, temperature_checks=receipts)
        validate_checks(info, receipt)
        for revised in (
            [],
            receipts[:-1],
            receipts + [receipts[0]],
            [dict(receipts[0], divisor=3.0), *receipts[1:]],
        ):
            with self.assertRaises(ValueError):
                validate_checks(info, dict(receipt, temperature_checks=revised))
        with self.assertRaises(ValueError):
            validate_checks(dict(info, groups=groups()[1:]), receipt)
        self.assertEqual(len(check_adapters(methods, warm)), 8)
        self.assertEqual({(r["key"], r["policy"]) for r in receipts}, set(SETTINGS))
        for key in ("dspark", "dspine"):
            changed = 0
            for (k, p), s in SETTINGS.items():
                if k != key or s.divisor == 1:
                    continue
                base = methods[k, s.control][1]
                cand = methods[k, p][1]
                self.assertIs(cand.model, base.model)
                self.assertIsNot(cand.bank[0][0], base.bank[0][0])
                self.assertEqual(cand.policy, base.policy)
                self.assertEqual(cand.refiner.divisor, s.divisor)
                a, b = base.refiner.tree, cand.refiner.tree
                changed += int(not torch.equal(a.lane, b.lane) or not torch.equal(a.parent, b.parent))
            self.assertGreater(changed, 0)
        pair = next(pair for pair, s in SETTINGS.items() if s.divisor == 2.0)
        methods[pair][1].refiner.divisor = 1.0
        with self.assertRaisesRegex(ValueError, "divisor"):
            check_scores(methods, warm)
        methods.pop(pair)
        with self.assertRaisesRegex(ValueError, "Missing"):
            check_scores(methods, warm)

    def test_controls_and_exported_width(self):
        listed = dict(groups())
        self.assertEqual(len(SETTINGS), 18)
        for (key, p), s in SETTINGS.items():
            self.assertIn(p, listed[key])
            self.assertIn(s.control, listed[key])
            self.assertIn(f"graph-{s.depth}", listed[key])
            self.assertTrue(torch.equal(pattern_for(key, p, "cpu"), pattern_for(key, s.control, "cpu")))
            r = dict(
                key=key,
                policy=p,
                count=s.depth + 2,
                ids=[0] * (s.depth + 2),
                rounds=1,
                seconds=1.0,
                accepted=s.depth,
                events=[[s.nodes, s.depth, s.depth + 1, 0]],
                reused=0,
            )
            check(r, 128)
            with self.assertRaises(ValueError):
                check(dict(r, events=[[s.nodes - 1, s.depth, s.depth + 1, 0]]), 128)

    def test_separate_joint_study(self):
        cfg = dict(
            tree_temperature=True,
            joint=True,
            search_sweep=False,
            depth_sweep=False,
            node_sweep=False,
            mtp=False,
            vocabulary=False,
            lengths=False,
            wide=False,
        )
        a = NS(**cfg)
        require_ordered_verifier(a)
        self.assertTrue(
            a.search_sweep and a.check_order and a.segments and a.uniform_silu and a.uniform_norm
        )
        for k in ("joint", "search_sweep", "node_sweep", "mtp", "vocabulary", "depth_sweep"):
            with self.assertRaises(ValueError):
                require_ordered_verifier(NS(**{**cfg, k: k != "joint"}))
