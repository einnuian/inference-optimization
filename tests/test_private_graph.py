"""Check private attention replay, timing and qualification with CPU fixtures."""
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

from test_golem_study import Clock
from test_golem_tiles import simulate
from test_packet_decode import Script, system
from test_tile_graph import CpuGraphs, projections
from training.reuse import golem_tiles as tiles, private_graph as graph


class PrivateGraph(TestCase):
    def test_capture_and_qualification(self):
        net = NS(linear=Mock())
        baseline = CpuGraphs(net, graph.CAPACITY, fixed=True, owners=4, row_limit=128)
        grouped = copy(baseline)
        grouped.graphs = {}
        _, warm = system()
        drafts = [Script(31) for _ in warm]
        with (patch.object(graph, "pair", return_value=(baseline, grouped)),
              patch.object(graph.torch.cuda, "max_memory_allocated", return_value=200),
              patch.object(graph.packet_checks, "products", return_value=projections()),
              patch.object(graph.private_checks, "challenges", return_value=["bytes"]) as check,
              patch.object(graph.private_checks, "validate") as validate,
              patch.object(graph.tile_graph, "capture_drafts", return_value=drafts),
              patch.object(grouped, "capture", wraps=grouped.capture) as capture):
            engines, _, checks = graph.prepare("root", {}, net, warm, {32})
            check.assert_called_once_with(baseline, grouped, warm)
            validate.assert_called_once_with(["bytes"])
            self.assertEqual(tuple(engines), ("baseline", "grouped"))
            self.assertEqual(len(grouped.graphs), 15+len(graph.private_checks.REORDERED))
            self.assertEqual(capture.call_count, len(grouped.graphs)-4)
            self.assertEqual(set(baseline.graphs)-set(grouped.graphs), {((0, 1, False),)})
            for owners in graph.private_checks.REORDERED:
                self.assertIn(tuple((i, 32, True) for i in owners), grouped.graphs)
            for change in [dict(capture_peak_bytes=0), dict(products=[]), dict(warm={})]:
                with self.assertRaises(ValueError):
                    graph.validate({**checks, **change})

    def test_mirrored_quartets_and_independent_component_replay(self):
        for n in (4, 24):
            with TemporaryDirectory() as tmp, patch.object(tiles, "ReplayClock", Clock):
                run = simulate(Path(tmp), n, graph)
            result = tiles.reconcile(**run)
            self.assertEqual(result["end_to_end"]["n_pairs"], n//4)
            self.assertIn("grouped_ms", result["end_to_end"])
            self.assertEqual([x["method"] for x in result["totals"]], list(graph.VARIANTS))
            for g in range(n//4):
                order = [x["method"] for x in run["rows"] if x["group"] == g]
                self.assertEqual(order[:2], order[2:][::-1])
            for name in graph.VARIANTS:
                count = sum(row["calls"] for row in run["rows"] if row["method"] == name)
                calls = sum(r["intervals"] for r in result["components"] if r["method"] == name
                            and r["component"] == "verifier" and r["clock"] == "cuda_stream")
                self.assertEqual(count, 2*calls)
            run["audits"][-1]["intervals"].pop()
            with self.assertRaises(ValueError):
                tiles.reconcile(**run)
