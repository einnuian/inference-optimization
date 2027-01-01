"""Check Golem's 128-row projection experiment with CPU graph stand-ins."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from test_golem_study import Clock
from test_golem_tiles import FixtureEngine, simulate
from test_packet_decode import Script, system
from test_static_qwen import TinyQwen
from test_tile_graph import CpuGraphs, projections
from training.reuse import golem_tiles as tiles, wide_graph as graph
from training.reuse.packet_layout import shapes


class ProjectionGraphs(CpuGraphs):
    grouped_attention = None

    def capture(self, blocks):
        key = self.key(blocks, 4, 128)
        self.graphs[key] = (self.projection(),)

    def verify(self, blocks):
        project, = self.graphs[self.key(blocks, 4, 128)]
        project(sum(b.tokens.numel() for b in blocks))
        return FixtureEngine.verify(self, blocks)


class WideGraph(TestCase):
    def test_capture_and_qualification(self):
        net = NS(linear=Mock())
        _, warm = system()
        drafts = [Script(31) for _ in warm]
        inputs = []

        def products(engine, *, linear):
            self.assertIs(linear, engine.projection())
            inputs.append((linear, torch.rand(8)))
            return projections()

        with (patch.dict("sys.modules", {"training.reuse.matmul": net}),
              patch.object(graph, "PairedQwen", ProjectionGraphs),
              patch.object(graph.torch.cuda, "max_memory_allocated", return_value=200),
              patch.object(graph.packet_checks, "products", side_effect=products),
              patch.object(graph.tile_graph, "capture_drafts", return_value=drafts)):
            engines, _, checks = graph.prepare("root", {}, net, warm, {32})
        self.assertEqual(tuple(engines), ("baseline", "wide"))
        base, wide = engines.values()
        self.assertIs(base.banks, wide.banks)
        self.assertTrue(all(bank.linear is net.linear and bank.uniform_norm and bank.uniform_silu
                            for bank in wide.banks))
        self.assertIsNone(base.grouped_attention)
        self.assertIsNone(wide.grouped_attention)
        self.assertEqual([fn for fn, _ in inputs], [net.linear, wide.projection()])
        self.assertTrue(torch.equal(inputs[0][1], inputs[1][1]))
        self.assertIs(wide.projection().func, net.linear)
        self.assertEqual(wide.projection().keywords, {"wide": True})
        self.assertEqual(set(base.graphs)-set(wide.graphs), {((0, 1, False),)})
        self.assertEqual(len(wide.graphs), 18)
        for key, captured in wide.graphs.items():
            self.assertEqual(captured is base.graphs[key], len(key) <= 2)
            self.assertIs(captured[0], net.linear if len(key) <= 2 else wide.projection())
        self.assertEqual({call.args[0] for call in net.linear.call_args_list if call.kwargs.get("wide")},
                         {96, 128})
        graph.validate(checks)
        for name in graph.VARIANTS:
            changed = deepcopy(checks)
            changed["products"][name].pop()
            with self.assertRaises(ValueError):
                graph.validate(changed)
        for change in (dict(products=projections()), dict(groups=[]), dict(warm={}), dict(capture_peak_bytes=0)):
            with self.assertRaises(ValueError):
                graph.validate({**checks, **change})

    @torch.inference_mode()
    def test_step_dispatches_every_layer_and_vocabulary_projection(self):
        net = TinyQwen().eval()
        base = graph.PairedQwen(net, 128, fixed=False, owners=4, row_limit=128)
        calls = []

        def linear(x, layer, *, wide):
            calls.append((x.size(1), layer, wide))
            return layer(x)

        with (patch.dict("sys.modules", {"training.reuse.matmul": NS(linear=linear)}),
              patch.object(graph, "PairedQwen", return_value=base),
              patch.object(graph.private_graph, "capture_trees")):
            candidate = graph._capture(net)["wide"]
        full = list(shapes(base, 32, True))[-1]
        modules = []
        for layer in net.model.layers:
            a, m = layer.self_attn, layer.mlp
            modules.extend([a.q_proj, a.k_proj, a.v_proj, a.o_proj, m.gate_proj, m.up_proj, m.down_proj])
        modules.append(net.head)
        for n in (3, 4):
            calls.clear()
            expected = base.step(full[:n])
            self.assertFalse(calls)
            actual = candidate.step(full[:n])
            self.assertEqual(calls, [(32*n, module, True) for module in modules])
            for a, b in zip(expected, actual, strict=True):
                self.assertTrue(torch.equal(a.logits, b.logits))

    def test_paired_results_name_the_wide_schedule(self):
        for n in (4, 24):
            with TemporaryDirectory() as tmp, patch.object(tiles, "ReplayClock", Clock):
                run = simulate(Path(tmp), n, graph)
            result = tiles.reconcile(**run)
            self.assertEqual([row["method"] for row in result["totals"]], ["baseline", "wide"])
            self.assertEqual(result["end_to_end"]["n_pairs"], n//4)
            self.assertIn("wide_ms", result["end_to_end"])
            self.assertEqual({row["method"] for row in result["components"]}, set(graph.VARIANTS))
            self.assertEqual([row["speedup"] for row in result["verifier"]], [1., 1., 2., 2.])
