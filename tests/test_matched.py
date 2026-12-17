import copy
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from training.candidate_retention import sha_file
from training.reuse.compact import Config
from training.reuse.extra import PARENT, PUBLIC_SHA, START, STATE_SHA
from training.reuse.matched import ARMS, fixed_runs, validate_training
from training.reuse.train import ANCHORS, BATCH, DATA_SHA, SEED, STEPS, TARGET


def fixture():
    shared = dict(model=asdict(Config()), teacher=TARGET, data=DATA_SHA, seed=SEED, order="identical",
                  batch=BATCH, anchors=ANCHORS, steps=STEPS, limit=STEPS, gpu="A6000", torch="2.9.1")
    m = {}
    for key, role in ARMS.items():
        mode = "uniform" if role == "uniform" else "prefix"
        sig = dict(shared, mode=mode, release=PARENT)
        if role == "extra":
            sig.update(release="child", intervention=dict(initial=STATE_SHA, pool=PUBLIC_SHA,
                       start=BATCH*START, count=7, sources={"one": 3, "two": 4}))
        m[key] = dict(signature=sig, progress=dict(step=STEPS, validated=STEPS, best={"step": 1536}))
    return m


class MatchedTests(unittest.TestCase):
    def test_allow_earlier_candidate_but_require_identical_final_training(self):
        m = fixture()
        validate_training(m)
        for key, field, value in [("compact", "data", "other"), ("compact-extra", "order", "later"),
                                  ("compact-uniform", "mode", "prefix"), ("compact", "seed", 4)]:
            other = copy.deepcopy(m)
            other[key]["signature"][field] = value
            with self.assertRaises(ValueError):
                validate_training(other)
        m["compact"]["progress"]["validated"] = STEPS-1
        with self.assertRaises(ValueError):
            validate_training(m)

    def test_check_data_fork_and_original_optimizer(self):
        for field, value in [("initial", "other"), ("pool", ""), ("start", START), ("count", 0)]:
            m = fixture()
            m["compact-extra"]["signature"]["intervention"][field] = value
            with self.assertRaises(ValueError):
                validate_training(m)

    def test_bind_to_final_validation_digests(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            runs = fixture()
            ids = {}
            for key, role in ARMS.items():
                folder = root/key
                folder.mkdir()
                (folder/"last.pt").write_text(key)
                (folder/"trained.json").write_text(json.dumps(runs[key]))
                ids[f"{role}-{STEPS}"] = sha_file(folder/"last.pt")
            swap = runs["compact-extra"]["signature"]["intervention"]
            (root/"compact-extra"/"experiment.json").write_text(json.dumps(swap))
            (root/"predictions.jsonl").write_text("results")
            meta = dict(data=DATA_SHA, teacher=TARGET, replay="reference",
                        sha256=sha_file(root/"predictions.jsonl"), revisions=ids)
            (root/"complete.json").write_text(json.dumps(meta))
            args = SimpleNamespace(compact=root/"compact", equal_weight=root/"compact-uniform",
                                   matched_extra=root/"compact-extra", final_replay=root)
            checked = fixed_runs(args)
            self.assertEqual(set(checked), set(ARMS))
            self.assertEqual(checked["compact"][0].name, "last.pt")
            (args.compact/"last.pt").write_text("different model")
            with self.assertRaises(ValueError):
                fixed_runs(args)
            args.equal_weight = None
            with self.assertRaises(ValueError):
                fixed_runs(args)
