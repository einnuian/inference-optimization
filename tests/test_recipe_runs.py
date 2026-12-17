"""Pair each exact compact checkpoint with the CPU replay and both timed policies."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from training.candidate_retention import sha_file
from training.reuse.compact import Config
from training.reuse.controlled import require_ordered_verifier
from training.reuse.graphdraft import prepare
from training.reuse.joint import check_adapters
from training.reuse.overlap import OverlapDraft
from training.reuse.recipe_runs import POLICIES, load_trained, signatures, training_set
from test_compact_graph import FakeTarget
from test_paired import row, write


class TestRecipeRuns(unittest.TestCase):
    def test_timing_requires_the_reference_and_the_validation_replay(self):
        args = NS(recipe_runs=["models"], recipe_panel="panel", final_replay="replay",
                  compact=None, equal_weight=None, matched_extra=None, mtp=True, joint=True,
                  wide=False, lengths=False, segments=False)
        require_ordered_verifier(args)
        self.assertTrue(args.segments and args.ordered and args.uniform_norm and args.uniform_silu)
        for key, value in [("compact", "other"), ("mtp", False), ("final_replay", None),
                           ("recipe_panel", None), ("joint", False)]:
            with self.assertRaises(ValueError):
                require_ordered_verifier(NS(**{**vars(args), key: value}))

    def test_only_unchanged_matched_weights_reach_timing(self):
        for step, extra, separate, repeat in (
                (256, False, False, False), (256, True, False, False), (256, True, True, False),
                (2304, False, False, False), (2304, False, False, True)):
            with self.subTest(step=step, repeated=repeat), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                panel, replay = root/"panel", root/"replay"
                panel.mkdir()
                replay.mkdir()
                rows = [row(i, i, panel="selection" if i < 128 else "additional") for i in range(384)]
                ref = write(panel, rows)
                with patch("training.reuse.recipe_runs.FEATURES", ref):
                    specs = signatures(step, wide_control=extra, detached=separate, repeated=repeat)
                    if repeat:
                        self.assertEqual(len(specs), 4)
                        self.assertEqual({s["revisit"]["rule"] for s in specs.values() if "revisit" in s},
                                         {"fixed", "redraw", "cycle"})
                    self.assertEqual("detached-matched-64-256" in specs, separate)
                for item in rows:
                    item["models"] = dict.fromkeys(specs, item["models"]["new"])
                write(replay, rows, ref)
                receipt = replay/"complete.json"
                m = json.loads(receipt.read_text())
                paths = []
                for name, signature in specs.items():
                    here = root/name
                    paths.append(here)
                    here.mkdir()
                    (here/"trained.json").write_text(json.dumps(dict(
                        signature=signature, progress=dict(step=step, validated=step,
                            rows=897637*9, anchors=129260*9))))
                    ck = here/("fixed-0256.pt" if step == 256 else "last.pt")
                    ck.write_text(name)
                    m["revisions"][name] = sha_file(ck)
                receipt.write_text(json.dumps(m))
                with patch("training.reuse.recipe_runs.FEATURES", ref):
                    actual, runs = training_set(paths[::-1], panel, replay)
                    self.assertEqual((actual, list(runs)), (step, ["compact-"+n for n in specs]))
                    with self.assertRaises(ValueError):
                        training_set(paths[1:]+[paths[1]], panel, replay)
                    if repeat:
                        receipt = paths[-1]/"trained.json"
                        data = json.loads(receipt.read_text())
                        data["progress"]["rows"] -= 1
                        receipt.write_text(json.dumps(data))
                        with self.assertRaisesRegex(ValueError, "valid prediction labels"):
                            training_set(paths, panel, replay)
                        data["progress"]["rows"] += 1
                        receipt.write_text(json.dumps(data))
                    ck.write_text("changed")
                    with self.assertRaises(ValueError):
                        training_set(paths, panel, replay)

    def test_different_update_counts_require_identical_turns_labels_and_replayed_weights(self):
        from training.reuse.recipe_runs import batch_signatures
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            panel, replay = root/"panel", root/"replay"
            panel.mkdir()
            replay.mkdir()
            rows = [row(i, i, panel="selection" if i < 128 else "additional") for i in range(384)]
            ref = write(panel, rows)
            with patch("training.reuse.recipe_runs.FEATURES", ref), \
                    patch("training.reuse.accumulation.FEATURES", ref):
                specs = batch_signatures()
                for item in rows:
                    item["models"] = dict.fromkeys(specs, item["models"]["new"])
                write(replay, rows, ref)
                info = replay/"complete.json"
                data = json.loads(info.read_text())
                paths = []
                for name, sig in specs.items():
                    here = root/name
                    paths.append(here)
                    here.mkdir()
                    step = sig["steps"]
                    progress = dict(step=step, validated=step, tokens=21000000, rows=8105875, anchors=1167256)
                    meta = dict(signature=sig, progress=progress)
                    (here/"trained.json").write_text(json.dumps(meta))
                    (here/"last.pt").write_text(name)
                    data["revisions"][name] = sha_file(here/"last.pt")
                info.write_text(json.dumps(data))
                for order in [paths, paths[::-1]]:
                    common_step, runs = training_set(order, panel, replay)
                    self.assertIsNone(common_step)
                    self.assertEqual([m["progress"]["step"] for _, _, m in runs.values()], [2304,288,36])
                    from training.reuse.recipe_runs import exposure
                    self.assertEqual(exposure(runs)["fixed_turns"], 18432)
                for folder in paths:
                    receipt = folder/"trained.json"
                    saved = receipt.read_text()
                    for field in ("anchors","rows","tokens","step","validated"):
                        bad = json.loads(saved)
                        bad["progress"][field] -= 1
                        receipt.write_text(json.dumps(bad))
                        with self.assertRaises(ValueError, msg=field):
                            training_set(paths, panel, replay)
                    receipt.write_text(saved)
                with self.assertRaises(ValueError):
                    training_set(paths[:-1], panel, replay)
                (paths[1]/"last.pt").write_text("different")
                with self.assertRaises(ValueError):
                    training_set(paths, panel, replay)

    def test_ten_pass_transfer_has_its_own_exposure_and_four_way_replay(self):
        from training.reuse.capacity import expected_counts
        from training.reuse.recipe_runs import transfer_signatures, exposure
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            panel, replay = root/"panel", root/"replay"
            panel.mkdir()
            replay.mkdir()
            rows = [row(i, i, panel="selection" if i < 128 else "additional") for i in range(384)]
            ref = write(panel, rows)
            with patch("training.reuse.recipe_runs.FEATURES", ref), \
                    patch("training.reuse.dspark_updates.FEATURES", ref):
                specs = transfer_signatures()
                for item in rows:
                    item["models"] = dict.fromkeys(specs, item["models"]["new"])
                write(replay, rows, ref)
                info = replay/"complete.json"
                data = json.loads(info.read_text())
                folders = []
                for name, sig in specs.items():
                    path = root/name
                    path.mkdir()
                    folders.append(path)
                    n = sig["steps"]
                    anchors, labels = (200000, 900000) if n == 360 else expected_counts(name)
                    progress = dict(step=n, validated=n, tokens=30000000, rows=labels, anchors=anchors)
                    (path/"trained.json").write_text(json.dumps(dict(signature=sig,progress=progress)))
                    ck = path/"last.pt"
                    ck.write_text(name)
                    data["revisions"][name] = sha_file(ck)
                info.write_text(json.dumps(data))
                step, runs = training_set(folders[::-1], panel, replay)
                self.assertIsNone(step)
                record = exposure(runs)
                self.assertNotIn("fixed_turns", record)
                self.assertEqual(list(record["turns_by_model"].values()), [18432,18432,18432,184320])
                self.assertEqual(list(record["updates_by_model"].values()), [2304,2304,2304,360])
                last = folders[-1]/"trained.json"
                saved = last.read_text()
                for field, bad in (("step",72), ("validated",36), ("anchors",10), ("rows",1800000)):
                    receipt = json.loads(saved)
                    receipt["progress"][field] = bad
                    last.write_text(json.dumps(receipt))
                    with self.assertRaises(ValueError, msg=field):
                        training_set(folders, panel, replay)
                last.write_text(saved)
                with self.assertRaises(ValueError):
                    training_set(folders[:-1], panel, replay)

    def test_confidence_control_requires_the_five_training_arms(self):
        for step, extra in ((2304, True), (2304, False), (256, False)):
            with self.assertRaises(ValueError):
                signatures(step, wide_control=extra, detached=True)

    @torch.inference_mode()
    def test_overlap_uses_identical_weights_for_recursive_chain_and_tree(self):
        torch.manual_seed(569)
        toy = Config(target=16, vocab=79, taps=(0, 1), window=6, slots=7,
                     width=16, ffn=32, heads=2, layers=1, rank=8)
        name = "overlap-matched-512-256"
        sig = signatures(256)[name]
        meta = dict(signature=sig, progress=dict(validated=256, step=256))
        key = "compact-"+name
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td)/"fixed-0256.pt"
            torch.save(dict(signature=sig, model=OverlapDraft(toy).state_dict(), best=dict(step=256)), ck)
            run = (ck, sha_file(ck), meta)
            with patch("training.reuse.diagnostic.OverlapDraft", side_effect=lambda: OverlapDraft(toy)):
                model, _ = load_trained(key, run, device="cpu")
                with self.assertRaises(ValueError):
                    load_trained("wrong", run, device="cpu")
                meta["progress"]["validated"] = 128
                with self.assertRaises(ValueError):
                    load_trained(key, run, device="cpu")
        self.assertIsInstance(model, OverlapDraft)
        target = FakeTarget()
        target.emb.bfloat16()
        target.head.bfloat16()
        adapters = prepare(model, key, POLICIES, target, capture=False)
        methods = {(key, p): (target, g) for p, g in adapters.items()}
        checks = check_adapters(methods, [("first", torch.randint(0, 79, (1, 11)))])
        self.assertEqual(len(checks), 1)
        self.assertEqual(checks[0]["matched"], 7)
