"""Check projection controls, request pairing and graph coverage before GPU execution."""
import csv
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from test_slot_score import sample, partial
from test_slot_benchmark import data, runtime
from training.candidate_retention import sha_file, write_json
from training.reuse import stream_benchmark as s
from training.reuse.draft_replay import subsets
from training.reuse.group_graph import LENGTHS, validate
from training.reuse.paired import export
from training.reuse.stream_export import FILES, PROJECTIONS, recheck
from training.reuse.stream_score import collect, summarize, validate_timing


def qualification():
    info = {k: dict(captures=15, extra_bytes=1024, seconds=1.) for k in ("individual", "shared")}
    info["arithmetic"] = [
        dict(call=c, owner=j, active=len(key), prefix=LENGTHS[j], scores=15*151936, different=0,
             max_error=0., mean_error=0., same_first_choice=15, same_top16_rows=15, same_structure=1,
             same_ids=1, same_tree=1, same_singles=True, same_eager=True, same_captured=True, same_original=j != 0)
        for c, key in enumerate(subsets(), 1) for j in key]
    return info


class GroupPanelTests(TestCase):
    def test_require_projected_score_and_path_agreement_on_every_subset(self):
        validate(qualification())
        for k, v in (("prefix", 37), ("same_first_choice", 14), ("same_structure", 0),
                     ("same_eager", False), ("same_singles", False), ("same_captured", False), ("different", 3)):
            q = qualification()
            q["arithmetic"][-1][k] = v
            with self.assertRaises(ValueError):
                validate(q)
        q = qualification()
        q["shared"]["extra_bytes"] = 0
        with self.assertRaises(ValueError):
            validate(q)

    @patch("torch.cuda.synchronize")
    def test_ordinary_private_and_shared_proposals_use_the_same_measured_clock(self, _):
        seen = []
        def group(requests):
            seen.append(tuple(r.owner for r in requests))
            return [(r.draft.propose(r.buffer, r.cache.get_seq_length())[0].ids, r.draft.refiner.tree)
                    for r in requests]

        engine, drafts = runtime()
        drafts.update(shared=group, individual=group, separate=group)
        p = dict(data(), grouped=True, controls=list(s.GROUP_ARMS))
        prompts = [torch.tensor([ids]) for ids in p["inputs"]]
        controls = []
        for method in ("slots/tree4", "slots/separate", "slots/individual", "slots/shared"):
            key = (0, "forward", 0, method)
            row = s.record(p, key, *s.measure(engine, drafts, method, prompts, 35, {32}, audit=True))
            validate_timing(p, key, row)
            controls.append((row["ids"], row["details"]))
        self.assertEqual(len(seen), 3*controls[0][1]["summary"]["calls"])
        self.assertEqual(controls, [controls[0]]*4)
        with self.assertRaises(ValueError):
            s.arms(2, True)

    def test_mirrored_runs_and_group_accounting(self):
        for n, grading in ((8, partial), (30, None)):
            with TemporaryDirectory() as tmp:
                folder = Path(tmp)
                p = sample(folder, n, projection=qualification())
                records, runs = collect(folder, p)
                scores = {}
                for file, rows in zip(FILES, summarize(records, p, grading), strict=True):
                    (folder/file).write_text(export(rows))
                    scores[file] = sha_file(folder/file)
                write_json(folder/"scored.json", dict(scores=scores, runs=runs))
                results = recheck(folder, p, grading)
                self.assertEqual(set(results), {*FILES, "allocations.csv", "projection-checks.csv", "capture.csv"})
                rows = list(csv.DictReader(StringIO(results["comparisons.csv"])))
                refs = {r["reference"] for r in rows if r["method"] == "slots/shared"}
                self.assertEqual(refs, {*s.NATIVE, "transformers/four", "slots/serial4", "slots/chain4",
                                        "slots/tree4", "slots/separate", "slots/individual"})
                self.assertEqual(len(results["allocations.csv"].splitlines()), 1+len(PROJECTIONS)*4*n)
                self.assertEqual(len(results["projection-checks.csv"].splitlines()), 33)
                with self.assertRaises(ValueError):
                    collect(folder, dict(p, controls=list(s.SLOT_ARMS)))
