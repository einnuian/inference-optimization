"""Compare live Compact policies at exactly matched training updates."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from training.candidate_retention import write_json
from training.reuse import retrieval_benchmark as bench
from training.reuse.artifacts import digest
from training.reuse.compact import Compact
from training.reuse.continuation import Continuation
from training.reuse.joint import check_adapters
from training.reuse.native_panel import RETRIEVAL_PROFILES, controlled_methods
from training.reuse.native_score import reference, validate_run

try:
    from test_compact import TOY
    from test_history_benchmark import Model
except ImportError:
    from .test_compact import TOY
    from .test_history_benchmark import Model


class TestRetrievalBenchmark(unittest.TestCase):
    def test_width_comparison_keeps_order_and_checks_all_cohorts(self):
        study = Path("/reference")
        self.assertEqual(set(bench.COHORTS), {"retrieval-width-"+str(s) for s in (42, 43, 44)})
        for profile, records in bench.COHORTS.items():
            self.assertEqual(set(records), {"compact", "compact-read", "compact-adapter", "compact-dense"})
            widths = [bench.WIDTH_RULES[p][0] for p in bench.policies(profile) if p in bench.WIDTH_RULES]
            self.assertEqual(widths, [15, 31])
            values = {}
            for k, (d, name, sha) in records.items():
                self.assertEqual(bench.checkpoint(study, profile, k), (study/d/"fixed-0256.pt", name, sha))
                values[k] = sha
            bench.validate_hashes(profile, values)
            with self.assertRaises(ValueError):
                bench.validate_hashes(profile, dict(values, compact="a"*64))
            with self.assertRaises(ValueError):
                bench.validate_checks(profile, dict.fromkeys(records, []))

    def test_hashes_and_registered_exposure(self):
        self.assertEqual(RETRIEVAL_PROFILES, bench.PROFILES)
        sha = {k: v[-1] for k, v in bench.EARLY.items()}
        bench.validate_hashes(bench.PILOT, sha)
        with self.assertRaises(ValueError):
            bench.validate_hashes(bench.PILOT, sha | {"compact-read": "7"*64})
        with self.assertRaises(ValueError):
            bench.validate_hashes(bench.FULL, sha)
        with TemporaryDirectory() as tmp:
            study = Path(tmp)
            f = study/"training"/bench.TRAIN/"prefix-matched-64-adapter"
            f.mkdir(parents=True)
            spec = dict(continuation="adapter", release=bench.TRAIN, limit=2304)
            counts = dict(anchors=1167256, rows=8105875, tokens=28875903, step=2304, validated=2304)

            def record(s, c):
                write_json(f/"trained.json", dict(signature=s, progress=c, fixed_sha256="a"*64))
                return bench.checkpoint(study, bench.FULL, "compact-adapter")

            self.assertEqual(record(spec, counts), (f/"fixed-2304.pt", "prefix-adapter-64-2304", "a"*64))
            for changes in (dict(release="bad"), dict(limit=256), dict(continuation="same-row")):
                with self.assertRaises(ValueError):
                    record(spec | changes, counts)
            with self.assertRaises(ValueError):
                record(spec, counts | dict(rows=8105874))

    @torch.inference_mode()
    def test_compare_on_same_prompts_and_restore_native_control(self):
        torch.manual_seed(21)
        net, decoder = Model(), Model()
        decoder.load_state_dict(net.state_dict())
        warm = [("A", torch.tensor([[3, 4, 5, 3]])), ("B", torch.tensor([[4, 4, 4]]))]
        for profile in bench.PROFILES:
            expected = controlled_methods(profile)
            size = 23 if profile in bench.COHORTS else 21
            self.assertEqual(len(expected), size)
            names, checks = [], {}
            students = {k: v[-1] for k, v in bench.arms(profile).items()} if profile != bench.FULL else {
                "compact": bench.history.CHECKPOINT, "compact-read": "3"*64, "compact-adapter": "e"*64}
            for key in bench.arms(profile):
                rule = {"compact-read": "same-row", "compact-adapter": "adapter"}.get(key)
                model = Continuation(rule, TOY) if rule else Compact(TOY)
                if rule:
                    model.gate.weight.normal_()
                runners, checks[key] = bench.prepare(model.eval(), decoder, net, warm, capture=False, profile=profile)
                self.assertIs(runners["compact", "native"][0], net)
                self.assertIs(runners["compact", "fresh"][0], decoder)
                self.assertEqual(reference(key+"/native"), "target/hf")
                self.assertEqual(reference(key+"/fresh"), "target/serial")
                named = {(key, p): v for (_, p), v in runners.items()}
                self.assertEqual(len(check_adapters(named, warm)), 4 if profile in bench.COHORTS else 2)
                names.extend(named)
            self.assertEqual(names, bench.methods(profile))
            self.assertEqual(names, expected[2:-1])
            data = dict(paths={"target": "/net/b"}, profile=profile, students=students)
            info = dict(method="controlled", requests=digest(data), target="b", weights=students)
            outputs = {k+"/"+p: (["c", "d"] if p == "native" else ["a", "b"]) for k, p in expected}
            cert = dict(retrieval=checks, outputs=outputs, widths=[1, 2], routes=[1]*8,
                        attention32=[1], truncation=[], temperature=[])
            validate_run(data, "controlled", info, cert)
            with self.assertRaises(ValueError):
                validate_run(data, "controlled", info | dict(weights={}), cert)
            with self.assertRaises(ValueError):
                validate_run(data, "controlled", info, cert | dict(retrieval={}))
            outputs["compact-read/graph-7"] = ["z", "b"]
            with self.assertRaises(ValueError):
                validate_run(data, "controlled", info, cert)

    def test_require_exact_tokens_and_stable_graph_traces(self):
        for profile in bench.PROFILES:
            records = {k+"/"+p: {(r, 0): dict(ids=[1, 2], rounds=1, accepted=0, trace="c"*64)
                                 for r in (0, 1)} for k, p in controlled_methods(profile)}
            records["compact-read/native"][0, 0]["ids"] = [1, 3]
            bench.validate_records(records, profile, 1)
            for key in ("compact/fresh", "compact-read/graph-7", "compact/"+bench.policies(profile)[-1]):
                for change in (dict(ids=[1, 0]), dict(trace="d"*64), dict(rounds=2)):
                    altered = copy.deepcopy(records)
                    altered[key][1, 0].update(change)
                    with self.assertRaises(ValueError):
                        bench.validate_records(altered, profile, 1)
            for r in (0, 1):
                records["compact-read/fresh"][r, 0]["trace"] = "f"*64
            with self.assertRaises(ValueError):
                bench.validate_records(records, profile, 1)
