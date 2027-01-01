"""Verify the paired development schedule, membership audit and pilot dependency on CPU."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

import test_tile_launcher
from test_golem_study import Clock, preflight
from test_packet_decode import Script, system
from training.reuse import golem_readout as experiment, golem_study, narrow, readout_order
from training.reuse.golem_readout import BASE, FIXED, METHODS, SERIAL, digest
from training.reuse.packet_decode import measure


class ChangedDraft(Script):
    def propose(self, tokens, pos):
        block, used = super().propose(tokens, pos)
        block.ids[:, ::2] += 1
        return block, used


def qualification():
    checks = preflight()
    checks["warm"][FIXED] = checks["warm"].pop(golem_study.BATCHED)
    checks["draft"] = [dict(owner=i, prefix=n, full_tie_sets=0, different=0, max_error=0.,
                            rounding_changed_sets=0, changed_sets_vs_full=0, reordered_sets=0,
                            same_full_tree=True) for i, n in enumerate(golem_study.LENGTHS)]
    checks["replay"] = experiment.readout_replay._receipt([1.]*48)
    checks["setup"] = dict(order_seconds=1., pack_seconds=.04, packed_bytes=32768*4096*2, id_bytes=32768*8)
    return checks


class ReadoutStudy(TestCase):
    def test_mirrored_timing_different_trees_exact_tokens_and_cost(self):
        engine, prompts = system()
        drafts = {SERIAL: [None]*4, BASE: [Script(31) for _ in prompts],
                  FIXED: [ChangedDraft(31) for _ in prompts]}
        data = dict(labels=list("0123"), count=4, inputs=[x[0].tolist() for x in prompts], cap=44, eos=[32],
                    methods=list(METHODS), layouts={k: list(v) for k, v in METHODS.items()})
        with TemporaryDirectory() as tmp, patch("builtins.print"), patch.object(golem_study, "ReplayClock", Clock), \
                patch.object(golem_study, "measure", side_effect=lambda *a, **k: measure(*a, **k, sync=lambda: None)):
            folder = Path(tmp)
            golem_study.evaluate(folder, engine, data, prompts, drafts, {32}, None, methods=METHODS)
            rows = golem_study.read_rows(folder/"timing.jsonl")
            audits = golem_study.read_rows(folder/"paths.jsonl")
        order = torch.arange(32768)

        def score(ids):
            return experiment.reconcile(data, rows, audits, ids, lambda i, _: "wrong" if i == 1 else "correct", .04)

        result = score(order)
        self.assertEqual((len(rows), len(audits)), (30, 15))
        self.assertTrue(all(c["identical"] and c["exact_references"] for c in result["comparisons"]))
        self.assertEqual([c["changed_proposals"] for c in result["stats"]["changes"]], [0, 0, 0, 3, 3])
        for r in result["stats"]["measured"]:
            width = {BASE: 151936, FIXED: 32768, SERIAL: 0}[r["method"]]
            self.assertEqual(r["draft_scores"], width*31*r["request_steps"])
        for r in result["totals"]:
            self.assertEqual(r["correct"], 6)
            self.assertAlmostEqual(r["seconds_with_one_pack"]-r["seconds"], .04 if r["method"] == FIXED else 0.)
        with self.assertRaisesRegex(ArithmeticError, "outside"):
            score(order+100)
        fixed = next(r for r in audits if r["method"] == FIXED and r["indices"] == [0])
        fixed["events"][0][0][4][0] += 1
        with self.assertRaisesRegex(ArithmeticError, "drift"):
            score(order)
        fixed["events"][0][0][4][0] -= 1
        rows[-1]["ids"][0][0] += 1
        with self.assertRaisesRegex(ArithmeticError, "diverged"):
            score(order)

    def test_qualification_guards(self):
        checks = qualification()
        experiment.validate_checks(checks)
        for key, value in (("pack_seconds", 0.), ("packed_bytes", 4), ("order_seconds", float("nan"))):
            with self.assertRaises(ValueError):
                experiment.validate_checks(dict(checks, setup={**checks["setup"], key: value}))
        checks["warm"][FIXED]["ids"] = "c"*64
        with self.assertRaises(ValueError):
            experiment.validate_checks(checks)


class ReadoutLauncher(TestCase):
    def test_sbatch(self):
        script = Path(experiment.__file__).with_suffix(".sbatch")
        guards = test_tile_launcher.TileLauncher().check_guards
        with patch.object(test_tile_launcher, "SCRIPT", script):
            for args in ((), ("4",), ("24", "p"), ("4", "p", "old"), ("24", "p", ""), ("8", "p")):
                self.assertIn("Usage", guards(*args).stderr)
            for args in (("4", "panel"), ("24", "panel", "pilot dir")):
                self.assertIn("HPML_VERIFIED_ROOT", guards(*args).stderr)
                self.assertIn("one visible GPU", guards(*args, visible="1,2").stderr)
                self.assertIn("Select an A6000", guards(*args, device="NVIDIA H100 NVL").stderr)

    def test_same_release_pilot_and_receipt_reconstruction(self):
        release = "a"*40
        parent = Path(self.enterContext(TemporaryDirectory()))/release
        pilot, dev = parent/"pilot", parent/"dev"
        order = torch.arange(67214)
        self.enterContext(patch.object(narrow, "ORDER_SHA", digest(order.tolist())))
        self.enterContext(patch.object(experiment, "load_order", return_value=(order, readout_order._receipt())))
        self.enterContext(patch.dict(os.environ, REUSE_COMMIT=release))

        def requests(root, study, count, profile, mirrored):
            ids = range(4) if count == 4 else range(8, 32)
            return dict(count=count, cap=experiment.CAP, labels=list(map(str, ids)), inputs=[[i] for i in ids],
                        warm=[[11], [7]], mirrored=mirrored, paths={"target": "/"+experiment.TARGET})

        def fake_run(args, data, *unused):
            args.out.mkdir(parents=True)
            experiment.write_json(args.out/"requests.json", data)
            (args.out/"timing.jsonl").write_text("{}\n")
            info = dict(gpu=experiment.GPUS[args.gpu], release=release, target=experiment.TARGET, begin_ns=1,
                        uuid="ab", host="unit", slurm="987", driver="1", method=experiment.PROGRAM, requests=digest(data))
            experiment.finish(args.out, info, dict(**qualification(), results={"comparisons": []}))

        common = ["--root", "root", "--study", "panel"]
        four = [*common, "--gpu", "A6000", "--count", "4", "--out", str(pilot)]
        follow = [*common, "--gpu", "L40", "--count", "24", "--out", str(dev)]
        prior = ["--pilot", str(pilot)]
        with patch("builtins.print"), patch("sys.stderr"), patch.object(experiment, "requests", requests), \
                patch.object(experiment, "run", side_effect=fake_run) as runner, \
                patch.object(experiment, "score", return_value={"comparisons": []}):
            for invalid in (four + prior, follow):
                with self.assertRaises(SystemExit):
                    experiment.main(["measure", *invalid])
            runner.assert_not_called()
            experiment.main(["measure", *four])
            experiment.main(["measure", *follow, *prior])
            experiment.main(["verify", *follow, *prior])
            self.assertEqual(runner.call_count, 2)
            with (pilot/"complete.json").open("a") as f:
                f.write(" ")
            with self.assertRaisesRegex(ValueError, "Changed experiment"):
                experiment.main(["verify", *follow, *prior])
            (pilot/"timing.jsonl").write_text("[]")
            with self.assertRaisesRegex(ValueError, "timings"):
                experiment.main(["measure", *follow, *prior])
            self.assertEqual(runner.call_count, 2)
