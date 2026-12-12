"""Use the exact selected two-layer checkpoint on both sides of the depth study."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from training.candidate_retention import sha_file
from training.reuse.capacity import OPTIONS, PRIMARY, choose, deepen, expected_counts, key_for
from training.reuse.compact import Compact, Config
from training.reuse.graphdraft import prepare
from training.reuse.joint import check_adapters
from training.reuse.overlap import OverlapDraft
from training.reuse.recipe_runs import DEPTH, POLICIES, depth_signatures, load_trained, training_set

from test_compact_graph import FakeTarget
from test_capacity import plan, recipe
from test_paired import row, write


class DepthPair(unittest.TestCase):
    def test_training_signatures_match_except_for_depth_and_recorded_selection(self):
        for name in OPTIONS:
            specs = depth_signatures(plan(name))
            old, new = specs[name], specs[key_for(name)]
            self.assertEqual(old, recipe(name))
            self.assertEqual(new["release"], DEPTH)
            self.assertEqual(new["model"], dict(old["model"], layers=4))
            for k in ("mode", "order", "seed", "steps", "anchors", "teacher", "data", "batch", "revisit"):
                self.assertEqual(old.get(k), new.get(k))
            self.assertEqual(new["capacity"]["parent"], name)

    def test_reference_identifies_both_the_recipe_and_the_checkpoint(self):
        with TemporaryDirectory() as tmp:
            dirs = [Path(tmp) / str(i) for i in range(5)]
            for d in dirs:
                d.mkdir()
            panel, screen, comparison, small, big = dirs
            primary = list(PRIMARY)
            name = primary[-1]
            pair = [name, key_for(name)]
            for d in (small, big):
                (d / "last.pt").write_text(d.name)
            digest = [sha_file(d / "last.pt") for d in (small, big)]
            source = [row(i, i, panel="selection" if i < 128 else "additional") for i in range(384)]
            receipt = write(panel, source)

            def data(d, keys, ids):
                for r in source:
                    good = row(0, 0)["models"]
                    r["models"] = {k: good["dspark" if k == name else "new"] for k in keys}
                write(d, source, receipt)
                f = d / "complete.json"
                m = json.loads(f.read_text())
                m["revisions"] = dict(zip(keys, ids))
                f.write_text(json.dumps(m))

            data(screen, primary, ["a" * 64, "b" * 64, digest[0]])
            data(comparison, pair, digest)

            def readback():
                return training_set([big, small], panel, comparison, selection_replay=screen)

            with (
                patch("training.reuse.capacity.FEATURES", receipt),
                patch("training.reuse.recipe_runs.FEATURES", receipt),
            ):
                specs = depth_signatures(choose(panel, screen))
                starts, labels = expected_counts(name)
                progress = dict(step=2304, validated=2304, tokens=129, rows=labels, anchors=starts)
                for n, d in zip(pair, [small, big]):
                    (d / "trained.json").write_text(
                        json.dumps(dict(signature=specs[n], progress=progress))
                    )
                self.assertEqual(list(readback()[1]), ["compact-" + s for s in pair])
                with self.assertRaises(ValueError):
                    training_set([big, small], panel, comparison)
                file = big / "trained.json"
                original = file.read_text()
                for k, v in (("tokens", 130), ("rows", labels + 1), ("anchors", starts - 1)):
                    m = json.loads(original)
                    m["progress"][k] = v
                    file.write_text(json.dumps(m))
                    with self.assertRaises(ValueError):
                        readback()
                file.write_text(original)
                data(comparison, pair, ["9" * 64, digest[1]])
                with self.assertRaisesRegex(ValueError, "two-layer control"):
                    readback()
                data(comparison, pair, digest)
                (big / "last.pt").write_text("changed")
                with self.assertRaisesRegex(ValueError, "timed weights"):
                    readback()

    @torch.inference_mode()
    def test_deeper_model_uses_the_same_tree_and_chain_adapter(self):
        toy = Config(
            target=16,
            vocab=79,
            taps=(0, 1),
            window=6,
            slots=7,
            width=16,
            ffn=32,
            heads=2,
            layers=2,
            rank=8,
        )
        target = FakeTarget()
        target.emb.bfloat16()
        target.head.bfloat16()
        with TemporaryDirectory() as tmp:
            ck = Path(tmp) / "last.pt"
            for name in ("prefix-2304", "overlap-matched-64-cycle-2304"):
                cls = Compact if name == "prefix-2304" else OverlapDraft
                small = cls(toy)
                sig = depth_signatures(plan(name))[key_for(name)]
                progress = dict(step=2304, validated=2304)
                meta = dict(signature=sig, progress=progress)
                torch.save(dict(meta, model=deepen(small).state_dict()), ck)
                key = "compact-" + key_for(name)
                with patch("training.reuse.diagnostic." + cls.__name__, side_effect=lambda: cls(toy)):
                    model, _ = load_trained(key, (ck, sha_file(ck), meta), device="cpu")
                self.assertEqual(model.c.layers, 4)
                adapters = prepare(model, key, POLICIES, target, capture=False)
                methods = {(key, p): (target, g) for p, g in adapters.items()}
                self.assertIs(adapters[POLICIES[0]].model, adapters[POLICIES[1]].model)
                checks = check_adapters(methods, [("warmup", torch.randint(0, 79, (1, 11)))])
                self.assertEqual([c["matched"] for c in checks], [7])
