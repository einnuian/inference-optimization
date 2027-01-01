"""Exercise the private attention launch guards and pilot dependency on CPU."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import test_tile_launcher
from training.reuse import golem_private as private, golem_tiles as tiles

RELEASE = "a"*40


class PrivateLauncher(TestCase):
    def test_sbatch_private_arguments(self):
        for mode in ("--private-attention", "--wide"):
            with self.subTest(mode=mode):
                self.check_sbatch_mode(mode)

    def check_sbatch_mode(self, mode):
        guards = test_tile_launcher.TileLauncher().check_guards
        for args in ((), ("4",), ("4", "panel", "pilot"), ("24", "panel"),
                     ("24", "panel", ""), ("24", "panel", "pilot", "more"), ("8", "panel")):
            with self.subTest(args=args):
                result = guards(mode, *args)
                self.assertEqual(result.returncode, 2)
                self.assertIn("Usage", result.stderr)
        for args in (("4", "my panel"), ("24", "my panel", "my pilot")):
            for device in ("NVIDIA RTX A6000", "NVIDIA L40", "NVIDIA L40S"):
                self.assertIn("HPML_VERIFIED_ROOT", guards(mode, *args, device=device).stderr)
            self.assertIn("Select an A6000", guards(mode, *args, device="NVIDIA H100 NVL").stderr)
            self.assertIn("one visible GPU", guards(mode, *args, visible="0,1").stderr)

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))/RELEASE
        self.pilot = self.root/"pilot"
        self.pilot.mkdir(parents=True)
        self.receipt = self.pilot/"complete.json"
        self.record()
        self.enterContext(patch.dict(os.environ, REUSE_COMMIT=RELEASE))
        self.register = self.enterContext(patch.object(tiles, "register", side_effect=self.plan))
        self.run = self.enterContext(patch.object(tiles, "run"))
        self.verify = self.enterContext(patch.object(tiles, "verify"))

    def record(self, release=RELEASE, gpu="NVIDIA RTX A6000"):
        identity = dict(release=release, gpu=gpu, method=private.private_graph.PROGRAM)
        self.receipt.write_text(json.dumps(dict(identity=identity)))

    def plan(self, args, graph):
        self.assertIs(graph, private.private_graph)
        return dict(count=args.count)

    def cli(self, action, count, pilot):
        argv = [action, "--root", "root", "--study", "panel", "--gpu", "L40S",
                "--out", str(self.root/"run"), "--count", str(count)]
        private.main(argv + (["--pilot", str(self.pilot)] if pilot else []))

    def test_pilot_is_mandatory_only_for_development(self):
        with patch("sys.stderr"):
            for action in ("verify", "measure"):
                for count, pilot in ((4, True), (24, False)):
                    with self.assertRaises(SystemExit) as error:
                        self.cli(action, count, pilot)
                    self.assertEqual(error.exception.code, 2)
        self.register.assert_not_called()
        self.run.assert_not_called()

    def test_pilot_measurement(self):
        self.cli("measure", 4, False)
        args, data, graph = self.run.call_args.args
        self.assertEqual(data, {"count": 4})
        self.assertIs(graph, private.private_graph)
        self.verify.assert_called_once_with(args, data, graph)

    def test_cross_gpu_pilot_before_measurement_and_reverification(self):
        for action in ("measure", "verify"):
            self.verify.reset_mock()
            self.run.reset_mock()
            self.cli(action, 24, True)
            first, second = self.verify.call_args_list
            pilot, plan, graph = first.args
            self.assertEqual((pilot.gpu, pilot.out, pilot.study, pilot.root),
                             ("A6000", self.pilot, Path("panel"), Path("root")))
            self.assertEqual(plan, {"count": 4})
            self.assertIs(graph, private.private_graph)
            args, data, graph = second.args
            self.assertEqual(args.gpu, "L40S")
            self.assertEqual(data, dict(count=24, pilot_sha256=private.sha_file(self.receipt)))
            self.assertIs(graph, private.private_graph)
            if action == "measure":
                self.run.assert_called_once_with(args, data, graph)
            else:
                self.run.assert_not_called()

    def test_reject_changed_release_and_unsupported_gpu(self):
        with patch.dict(os.environ, REUSE_COMMIT="b"*40), patch("sys.stderr"), self.assertRaises(SystemExit):
            self.cli("measure", 4, False)
        for changes in (dict(release="b"*40), dict(gpu="NVIDIA H100 NVL")):
            self.record(**changes)
            with self.assertRaises(ValueError):
                self.cli("measure", 24, True)
        self.register.assert_not_called()
        self.run.assert_not_called()

    def test_failed_or_changed_pilot_blocks_measurement(self):
        self.verify.side_effect = ArithmeticError("lockstep failed")
        with self.assertRaisesRegex(ArithmeticError, "lockstep"):
            self.cli("measure", 24, True)
        self.verify.side_effect = lambda *_: self.record(gpu="NVIDIA L40")
        with self.assertRaisesRegex(ValueError, "changed during verification"):
            self.cli("measure", 24, True)
        self.run.assert_not_called()


class PrivateReceipts(TestCase):
    def test_development_verification_binds_the_exact_pilot(self):
        for graph in (private.private_graph, private.wide_graph):
            with self.subTest(program=graph.PROGRAM):
                self.check_receipts(graph)

    def check_receipts(self, graph):
        root = Path(self.enterContext(TemporaryDirectory()))/RELEASE
        pilot, run = root/"pilot", root/"run"

        def requests(root, study, count, profile, mirrored):
            labels = range(4) if count == 4 else range(8, 32)
            return dict(count=count, labels=list(map(str, labels)), inputs=[[i] for i in labels],
                        cap=tiles.CAP, warm=[[8], [9]], mirrored=mirrored, paths={"target": "/"+tiles.TARGET})

        def write_fixture(args, data, graph):
            args.out.mkdir(parents=True)
            tiles.write_json(args.out/"requests.json", data)
            (args.out/"timing.jsonl").write_text("{}\n")
            info = dict(method=graph.PROGRAM, gpu=tiles.GPUS[args.gpu], uuid="abc", slurm="5",
                        host="node", driver="1", release=RELEASE, target=tiles.TARGET,
                        begin_ns=1, requests=tiles.digest(data))
            tiles.finish(args.out, info, dict(qualification={}, results={"speedup": 0.8}))

        with (patch.dict(os.environ, REUSE_COMMIT=RELEASE), patch("builtins.print"),
              patch.object(tiles, "requests", requests), patch.object(tiles, "run", write_fixture),
              patch.object(tiles, "score", return_value={"speedup": 0.8}),
              patch.object(graph, "validate")):
            common = ["--root", "root", "--study", "panel"]
            wide = graph is private.wide_graph
            flags = ["--wide"] if wide else []
            private.main(["measure", *flags, *common, "--gpu", "A6000", "--count", "4", "--out", str(pilot)])
            self.assertTrue(tiles.read(pilot/"requests.json")["pilot_lockstep"])
            dev = [*common, "--gpu", "L40", "--count", "24", "--out", str(run), "--pilot", str(pilot)]
            other = dev if wide else [*dev, "--wide"]
            dev = [*flags, *dev]
            for action in ("measure", "verify"):
                with self.assertRaisesRegex(ValueError, "same program"):
                    private.main([action, *other])
            self.assertFalse(run.exists())
            private.main(["measure", *dev])
            plan = tiles.read(run/"requests.json")
            self.assertEqual(plan["program"], graph.PROGRAM)
            self.assertEqual(plan["methods"], list(graph.VARIANTS))
            private.main(["verify", *dev])
            # A whitespace change leaves the pilot valid and changes its exact file digest.
            with (pilot/"complete.json").open("a") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "Changed experiment"):
                private.main(["verify", *dev])
            with (pilot/"timing.jsonl").open("a") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "timings"):
                private.main(["verify", *dev])
