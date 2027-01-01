"""Exercise full request generation, paired timing reconstruction and read-only verification."""
from copy import copy, deepcopy
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from test_packet_decode import Script, system
from test_paired_decode import Engine, output
from training.reuse import golem_tiles as tiles
from training.reuse.packet_decode import measure


class FixtureEngine(Engine):
    def verify(self, blocks):
        outputs = []
        for block in blocks:
            bank = self.banks[block.owner]
            bank.storage[0, block.slots, 0] = block.tokens[0].float()
            out = output(block.tokens)
            out.hidden_states = (out.hidden_states[1], out.hidden_states[1])
            outputs.append(out)
        return outputs


def fixture(n, graph=tiles.tile_graph):
    template, prompts = system()
    engine = FixtureEngine()
    engine.banks = template.banks
    for bank in engine.banks:
        bank.storage = bank.storage.float()
    prompts[1] = torch.tensor([[25]])
    prompts = [torch.cat([torch.tensor([[i]]), p], dim=1) for i in range(n//4) for p in prompts]
    data = dict(count=n, methods=list(graph.VARIANTS), layouts={k: [32, True] for k in graph.VARIANTS},
                cap=44, eos=[32], inputs=[p[0].tolist() for p in prompts],
                program=graph.PROGRAM, component_clocks=graph.COMPONENTS,
                paths={"target": "/scratch/"+tiles.TARGET})
    refs = {name: copy(engine) for name in graph.VARIANTS}
    return data, refs, prompts


def simulate(folder, n, graph=tiles.tile_graph):
    data, engines, prompts = fixture(n, graph)

    def timed(engine, *args):
        ticks = count()
        result = measure(engine, *args, sync=lambda: None, clock=ticks.__next__)
        if engine is engines["baseline"]:
            result["seconds"] *= 2
        return result

    def cuda_ms(engine, blocks):
        return float(len(blocks)) * (2 if engine is engines["baseline"] and len(blocks) > 2 else 1)

    with patch.object(tiles, "replay_ms", cuda_ms), patch.object(tiles, "measure", timed), patch("builtins.print"):
        tiles.evaluate(folder, engines, data, prompts, [Script(31) for _ in range(4)])
    return dict(data=data, rows=tiles.read_rows(folder/"timing.jsonl"), truth=tiles.read(folder/"serial.json"),
                audits=tiles.read_rows(folder/"paths.jsonl"), probes=tiles.read_rows(folder/"probes.jsonl"),
                grades=["correct", "wrong", "capped", "correct"]*(n//4))


class GolemTiles(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))/"release"/"run"
        self.folder.mkdir(parents=True)

    def test_development_registration(self):
        args = NS(count=24, gpu="L40S", root="root", study="panel")
        plan = dict(mirrored=True, labels=list(map(str, range(8, 32))), inputs=[[i] for i in range(24)], cap=2048, warm=[[8], [9]])
        with patch.object(tiles, "requests", return_value=plan) as get:
            data = tiles.register(args)
            get.assert_called_once_with("root", "panel", 24, "dspine-depth", mirrored=True)
            self.assertEqual(data["methods"], ["baseline", "interleaved"])
            for name, value in (("count", 192), ("gpu", "H100"), ("count", 8)):
                with patch.object(args, name, value), self.assertRaises(ValueError):
                    tiles.register(args)
            plan["labels"][0] = "0"
            with self.assertRaises(ValueError):
                tiles.register(args)

    def test_full_development_and_tail_controls(self):
        run = simulate(self.folder, 24)
        result = tiles.reconcile(**run)
        self.assertEqual(len(run["rows"]), 24)
        self.assertEqual(len(run["audits"]), 48)
        self.assertEqual(result["end_to_end"]["n_pairs"], 6)
        self.assertEqual(result["end_to_end"]["speedup_ci95"], [2., 2.])
        self.assertEqual([r["rows"] for r in result["verifier"]], [32, 64, 96, 128])
        self.assertEqual([r["speedup"] for r in result["verifier"]], [1., 1., 2., 2.])
        left, right = result["totals"]
        self.assertEqual(left["tokens"], sum(map(len, run["truth"]))*2)
        self.assertEqual(left["requests"], 48)
        self.assertEqual(left["correct"], 24)
        self.assertEqual(left["calls_by_live"], right["calls_by_live"])
        self.assertEqual(sum(left["calls_by_live"].values()),
                         sum(r["calls"] for r in run["rows"] if r["method"] == "baseline"))
        self.assertEqual(left["gpu_s_correct"], left["seconds"]/24)
        self.assertEqual(left["tokens_s"]*2, right["tokens_s"])

    def test_reject_hidden_drift_before_timing(self):
        data, engines, prompts = fixture(4)
        candidate = engines["interleaved"]
        verify = candidate.verify

        def changed(blocks):
            outputs = verify(blocks)
            outputs[0].hidden_states = (outputs[0].hidden_states[0]+1, outputs[0].hidden_states[1])
            return outputs

        with patch.object(candidate, "verify", changed), patch.object(tiles, "replay_ms") as replay:
            with self.assertRaisesRegex(ArithmeticError, "hidden states"):
                tiles.probe(0, engines, prompts, [Script(31) for _ in prompts], data["cap"], {32})
            replay.assert_not_called()

    def test_reject_mismatches(self):
        run = simulate(self.folder, 4)
        result = tiles.reconcile(**dict(run, grades=["wrong"]*4))
        self.assertIsNone(result["end_to_end"]["speedup_ci95"])
        self.assertIsNone(result["totals"][0]["gpu_s_correct"])
        for change in (
            lambda r: r["rows"].pop(),
            lambda r: r["rows"][0].update(method="other"),
            lambda r: r["rows"][1]["ids"][0].__setitem__(0, 4),
            lambda r: r["rows"][0]["steps"][0][0].__setitem__(1, 0),
            lambda r: r["rows"][0]["ready"].__setitem__(1, float("nan")),
            lambda r: r["rows"][0].update(seconds=0),
            lambda r: r["audits"][-1]["events"][0][5].__setitem__(-1, 99),
            lambda r: r["probes"][0]["samples"][0]["order"].reverse(),
            lambda r: r["probes"][0]["samples"][1]["ms"].__setitem__(0, -1.),
            lambda r: r["probes"][0].update(trees="a"*64),
        ):
            changed = deepcopy(run)
            change(changed)
            with self.assertRaises((ArithmeticError, ValueError)):
                tiles.reconcile(**changed)

    def test_verify_persistent_snapshot_and_receipts(self):
        run = simulate(self.folder, 4)
        original = run["data"]
        tiles.write_json(self.folder/"requests.json", original)
        args = NS(out=self.folder, root="root", study="study", gpu="A6000")
        current = dict(original, paths={"target": "/persistent/"+tiles.TARGET})
        info = dict(method=original["program"], gpu=tiles.GPUS[args.gpu], uuid="abc", slurm="5",
                    host="node", driver="1", release="release", target=tiles.TARGET,
                    begin_ns=1, requests=tiles.digest(original))
        items = [NS(index=i, gold=i) for i in range(32)]
        with patch("transformers.AutoTokenizer.from_pretrained") as tok, patch("builtins.print"), \
                patch.object(tiles, "verified", return_value=items), patch.object(tiles, "grade", return_value="correct"), \
                patch.object(tiles.tile_graph, "validate") as qualify:
            result = tiles.score(args, original, run["rows"])
            tiles.finish(self.folder, info, dict(qualification={}, results=result))
            times = {f: f.stat().st_mtime_ns for f in self.folder.iterdir()}
            tiles.verify(args, current)
            self.assertEqual(tok.call_args.args[0], current["paths"]["target"])
            qualify.assert_called_once_with({})
            self.assertEqual(times, {f: f.stat().st_mtime_ns for f in self.folder.iterdir()})
            with (self.folder/"timing.jsonl").open("a") as stream:
                stream.write("\n")
            with self.assertRaises(ValueError):
                tiles.verify(args, current)

    def test_graph_replay_clock(self):
        begin, end = Mock(), Mock()
        begin.elapsed_time.return_value = 20.
        graph = Mock()
        engine = NS(key=lambda *args: "pair", banks=[1, 2], row_limit=128, graphs={"pair": (graph,)})
        with patch.object(torch.cuda, "Event", side_effect=[begin, end]):
            self.assertEqual(tiles.replay_ms(engine, []), 20./tiles.INNER)
        self.assertEqual(graph.replay.call_count, tiles.INNER+1)
        end.synchronize.assert_called_once_with()
        begin.elapsed_time.assert_called_once_with(end)
