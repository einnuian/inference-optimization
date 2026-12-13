import copy
import unittest

import torch
from training.reuse.compact import Compact
from training.reuse.history_benchmark import CHECKPOINT, RULES, checks, explicit, methods_for, validate
from training.reuse.joint import check_adapters
from training.reuse.native_panel import controlled_methods
from training.reuse.native_score import reference, validate_run
from training.reuse.artifacts import digest
try:
    from test_compact import TOY, Frozen
    from test_history_graph import packed
except ImportError:
    from .test_compact import TOY, Frozen
    from .test_history_graph import packed


class Model(Frozen):
    all_pos = torch.arange(256)

    def make_cache(self):
        return None

    def forward(self, prompt, *args, **kwargs):
        result = self.model(prompt)
        result.logits = self.head(result.last_hidden_state[:, -1:])
        return result


class BenchmarkTests(unittest.TestCase):
    @torch.inference_mode()
    def test_order_and_path_controls(self):
        torch.manual_seed(29)
        net, decoder = Model(), Model()
        decoder.load_state_dict(net.state_dict())
        model = Compact(TOY).eval()
        methods = methods_for(model, decoder, net, capture=False)
        self.assertIs(methods["compact", "native"][0], net)
        self.assertIs(methods["compact", "fresh"][0], decoder)
        expected = controlled_methods("compact")
        self.assertEqual(list(methods), [m for m in expected if m[0] == "compact"])
        self.assertEqual(reference("compact/native"), "target/hf")
        self.assertEqual(reference("compact/graph-7"), "target/serial")
        warm = [("A", torch.tensor([[3, 4, 5, 3]])), ("B", torch.tensor([[4, 4, 4]]))]
        history = checks(methods, warm)
        self.assertEqual(len(history), 8)
        self.assertEqual(len(check_adapters(methods, warm)), 6)
        data = dict(profile="compact", paths={"target": "/a/b"}, compact=CHECKPOINT)
        info = dict(method="controlled", requests=digest(data), target="b", weights={"compact": CHECKPOINT})
        cert = dict(history=history, outputs={"/".join(m): ["a", "b"] for m in expected},
                    widths=[1, 2], routes=[1]*8, attention32=[1], truncation=[], temperature=[])
        cert["outputs"]["compact/native"] = ["abc", "def"]
        validate_run(data, "controlled", info, cert)
        with self.assertRaises(ValueError):
            validate_run(data, "controlled", {**info, "weights": {}}, cert)
        with self.assertRaises(ValueError):
            validate(history[:-1])
        bad = copy.deepcopy(history)
        bad[0]["changes"][1] = 0
        with self.assertRaises(ValueError):
            validate(bad)
        bad = copy.deepcopy(history)
        bad.append(history[0])
        with self.assertRaises(ValueError):
            validate(bad)

    def test_masks_and_repeated_paths(self):
        nodes = ((2,), (3,), (2, 7), (3, 7))
        ids, tree = packed(nodes)
        self.assertEqual(explicit(ids, tree), nodes)
        tree.visible[0, 3, 0] = True
        with self.assertRaises(ValueError):
            explicit(ids, tree)
        with self.assertRaises(ValueError):
            explicit(*packed(((1,), (1,))))
        for p, (width, _) in RULES.items():
            self.assertTrue(p.endswith("-flex-shared"))
            self.assertIn(f"w{width}-", p)
