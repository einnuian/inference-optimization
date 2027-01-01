"""Check the Compact timing path, matched checkpoint and pilot receipt on CPU."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import torch

from test_compact_group import setup
from test_compact_group_checks import draft_receipt
from test_compact_group_records import panel
from test_golem_study import Clock, preflight
from test_packet_decode import system
from test_paired_decode import output
from training.reuse import compact_group_study as study, golem_study
from training.reuse.compact_group_records import BASE, GROUPED, METHODS, SERIAL, reconcile
from training.reuse.packet_decode import measure


def qualification():
    checks = preflight()
    checks["draft"] = draft_receipt()
    checks["warm"] = {m: dict(ids="a"*64, single="b"*64, batch="b"*64) for m in METHODS}
    return checks


def requests(root, folder, count, profile, mirrored):
    data, *_ = panel(count)
    data.update(profile=profile, mirrored=mirrored, warm=[[88], [99]], paths={"target": "/"+study.TARGET})
    return data


class CompactStudy(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("builtins.print"))

    @torch.inference_mode()
    def test_live_tiny_compact_full_schedule(self):
        engine, prompts = system()
        states, _, group = setup()
        drafts = {SERIAL: [None]*4, BASE: states, GROUPED: states}
        data = dict(count=4, labels=list("0123"), inputs=[x[0].tolist() for x in prompts], cap=8, eos=[32],
                    methods=list(METHODS), layouts={k: list(v) for k, v in METHODS.items()})

        def features(ids):
            result = output(ids)
            x = states[0].embed(ids)
            result.hidden_states = (None, x, -x)
            return result

        shapes = []
        head = states[0].head
        with head.register_forward_pre_hook(lambda module, x: shapes.append(tuple(x[0].shape))), \
                patch("test_paired_decode.output", features), patch.object(golem_study, "ReplayClock", Clock), \
                patch.object(golem_study, "measure", side_effect=lambda *a, **k: measure(*a, **k, sync=lambda: None)):
            golem_study.evaluate(self.root, engine, data, prompts, drafts, {32}, group,
                                 methods=METHODS, grouped_method=GROUPED)
        rows = golem_study.read_rows(self.root/"timing.jsonl")
        audits = golem_study.read_rows(self.root/"paths.jsonl")
        result = reconcile(data, rows, audits, lambda *_: "correct")
        self.assertEqual((len(rows), len(audits)), (30, 15))
        expected = []
        for r in rows + audits:
            if r["method"] == SERIAL:
                continue
            lengths = list(map(len, r["steps"] if "steps" in r else r["events"]))
            for i in range(max(lengths)):
                live = sum(length > i for length in lengths)
                if r["method"] == GROUPED and live > 1:
                    expected.append((7*live, head.in_features))
                else:
                    expected.extend([(1, 7, head.in_features)]*live)
        self.assertEqual(shapes, expected)
        self.assertTrue(all(c["identical"] and c["exact_references"] for c in result["comparisons"]))
        control, treatment = result["stats"]["measured"][-2:]
        self.assertLess(treatment["draft_head_calls"], control["draft_head_calls"])
        self.assertEqual(treatment["draft_scores"], control["draft_scores"])

    def test_checkpoint_requires_full_training_provenance(self):
        path = self.root/"fixed-4608.pt"
        path.write_bytes(b"synthetic")
        sha = study.sha_file(path)
        self.enterContext(patch.dict(study.FIXED, {4608: sha}))
        args = NS(root=self.root, match=self.root)
        refs = {"dspark": "a"*64, "dflash": "b"*64}
        for method, checksum in refs.items():
            folder = self.root/"study-local-round1"/(method+"-s42")
            folder.mkdir(parents=True)
            study.write_json(folder/"training-complete.json", dict(checkpoint_sha256=checksum))
        meta = dict(order_sha256="c"*64, turns=36864, distinct_replies=18614, tokens=57695503, references=refs)
        spec = dict(order=meta["order_sha256"], matched_round1=meta, limit=4608, anchors=64, seed=42, batch=8)
        receipt = dict(signature=spec, epoch_files={str(k): v for k, v in study.FIXED.items()},
                       selected_sha256=sha, progress=dict(validated=4608))
        record = self.root/"trained.json"
        study.write_json(record, receipt)
        model = NS(c=study.Config())
        with patch.object(study, "read_compact", return_value=("prefix-4608", model, sha)) as load:
            self.assertEqual(study.checkpoint(args), (model, dict(model=study.COMPACT, sha256=sha,
                                                                 training=study.digest(receipt))))
            load.assert_called_once_with(path, receipt=receipt)
            load.return_value = ("prefix-2304", model, sha)
            with self.assertRaisesRegex(ValueError, "weights"):
                study.checkpoint(args)
            del refs["dspark"]
            record.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "original"):
                study.checkpoint(args)
            refs["dspark"] = "a"*64
            record.write_text(json.dumps(receipt))
            path.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "original"):
                study.checkpoint(args)
            self.assertEqual(load.call_count, 2)

    def test_registration_and_warmup_guards(self):
        checks = qualification()
        checks["warm"][GROUPED]["batch"] = "c"*64
        study.validate_checks(checks)
        for method, field in ((GROUPED, "single"), (SERIAL, "batch"), (BASE, "ids")):
            changed = qualification()
            changed["warm"][method][field] = "c"*64
            with self.assertRaises(ValueError):
                study.validate_checks(changed)
        args = NS(count=4, root=None, study=None, gpu="L40")
        data = requests(None, None, 4, study.PROFILE, True)
        for field, value in (("cap", 16), ("labels", list("4567")), ("eos", []), ("inputs", [[1]]*4),
                             ("warm", [[-1], [22]]), ("warm", [[33], [study.Config.vocab]])):
            with patch.object(study, "requests", return_value={**data, field: value}), self.assertRaises(ValueError):
                study.register(args, {})
        for count, gpu in ((192, "L40"), (4, "H100")):
            with self.assertRaises(ValueError):
                study.register(NS(count=count, gpu=gpu), {})

    def test_pilot_reconstruction_and_release(self):
        release = "a"*40
        pilot = self.root/release/"pilot"
        dev = self.root/release/"dev"
        self.enterContext(patch.dict(os.environ, REUSE_COMMIT=release))
        self.enterContext(patch.object(study, "checkpoint", return_value=(None, {"sha256": "b"*64})))
        self.enterContext(patch.object(study, "requests", requests))
        self.enterContext(patch("sys.stderr"))

        def fake_run(args, data, model):
            args.out.mkdir(parents=True)
            study.write_json(args.out/"requests.json", data)
            _, rows, audits = panel(args.count)
            for name, values in (("timing", rows), ("paths", audits)):
                (args.out/(name+".jsonl")).write_text("".join(json.dumps(row)+"\n" for row in values))
            info = dict(gpu=study.GPUS[args.gpu], release=release, target=study.TARGET, begin_ns=1,
                        uuid="ab", host="unit", slurm="987", driver="1", method=study.PROGRAM,
                        requests=study.digest(data), torch="1", cuda="1", transformers="1",
                        setup_peak=10, evaluation_peak=9, reserved=12, memory=20)
            study.finish(args.out, info, dict(**qualification(), results=fake_score(args, data, rows)))

        def fake_score(args, data, rows):
            audits = golem_study.read_rows(args.out/"paths.jsonl")
            return reconcile(data, rows, audits, lambda *_: "correct")

        common = ["--root", "root", "--study", "panel", "--match", "match"]
        four = [*common, "--gpu", "A6000", "--count", "4", "--out", str(pilot)]
        follow = [*common, "--gpu", "L40", "--count", "24", "--out", str(dev)]
        prior = ["--pilot", str(pilot)]
        with patch.object(study, "run", side_effect=fake_run) as run, patch.object(study, "score", fake_score):
            for invalid in (four+prior, follow, [*four, "--count", "192"], [*four, "--gpu", "H100"]):
                with self.assertRaises(SystemExit):
                    study.main(["measure", *invalid])
            run.assert_not_called()
            study.main(["measure", *four])
            study.main(["measure", *follow, *prior])
            study.main(["verify", *follow, *prior])
            self.assertEqual(run.call_count, 2)
            with (pilot/"complete.json").open("a") as out:
                out.write(" ")
            with self.assertRaisesRegex(ValueError, "Changed experiment"):
                study.main(["verify", *follow, *prior])
            (pilot/"timing.jsonl").write_text("[]")
            with self.assertRaisesRegex(ValueError, "timings"):
                study.main(["measure", *follow, *prior])
            self.assertEqual(run.call_count, 2)
