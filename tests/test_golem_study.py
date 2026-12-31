"""Replay a complete four-request CPU fixture and check the GPU qualification records."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from test_golem_batch import setup
from test_packet_decode import Script, system
from training.reuse import golem_study as study
from training.reuse.packet_checks import MULTI
from training.reuse.packet_decode import measure as timed


def preflight():
    return dict(
        groups=[dict(width=w, routed=tree, prefix=study.LENGTHS[i], owner=i, owners=list(g),
                     identical_decisions=w, first_changed_state=None, identical_cache=True, identical_logits=True)
                for w, tree in study.LAYOUTS for g in MULTI for i in g],
        draft=[dict(owners=list(g), owner=i, prefix=study.LENGTHS[i], cache_checked=True, same_original=len(g) == 1)
               for g in study.subsets() for i in g],
        products=[[k, n, *w] for k, w in zip(study.PRODUCTS, study.WEIGHTS, strict=True)
                  for n in (65, 96, 128)],
        warm={m: dict(ids="a"*64, single="b"*64, batch="b"*64) for m in study.METHODS},
    )


def group(active):
    return [(q.draft.propose(q.buffer, q.cache.get_seq_length())[0].ids, q.draft.refiner.tree)
            for q in active]


class Clock:
    def __init__(self):
        self.points = []

    def __call__(self, name, live):
        self.points.append([name, live, .1, .2, .05])

    def intervals(self):
        return self.points[1:]


class GolemStudy(TestCase):
    def test_qualification_requires_all_groups_and_singleton_parity(self):
        checks = preflight()
        study.validate_checks(checks)
        for key in ("groups", "draft", "products"):
            with self.assertRaises(ValueError):
                study.validate_checks({**checks, key: checks[key][1:]})
        changed = deepcopy(checks)
        changed["products"][0] = changed["products"][0][:2]
        with self.assertRaises(ValueError):
            study.validate_checks(changed)
        checks["draft"][0]["same_original"] = False
        with self.assertRaises(ValueError):
            study.validate_checks(checks)
        for key in ("ids", "single"):
            changed = preflight()
            changed["warm"][study.BATCHED][key] = "c"*64
            with self.assertRaises(ValueError):
                study.validate_checks(changed)

    @torch.inference_mode()
    def test_detect_skipped_writes_and_inactive_changes(self):
        net, ds, batch = setup()
        lengths = (32, 33, 41, 128)
        for d, n in zip(ds, lengths, strict=True):
            tokens = torch.randint(0, 40, (1, n+1))
            d.begin(tokens, net(tokens[:, :n]), None, n)
            d.stage(tokens, n)
        key = (0, 3)
        _, result = study.replay_checked(batch, key, lengths)
        with patch.object(batch, "replay", return_value=result), self.assertRaisesRegex(ArithmeticError, "skipped"):
            study.replay_checked(batch, key, lengths)
        replay = batch.replay
        def corrupt(owners):
            ds[1].bank[0][0].add_(12)
            return replay(owners)
        with patch.object(batch, "replay", corrupt), self.assertRaisesRegex(ArithmeticError, "inactive"):
            study.replay_checked(batch, key, lengths)

    def test_live_counts_and_nonfinite_times(self):
        row = dict(indices=[0, 1, 2, 3], events=[[1], [], [1, 2], [1]], method=study.BASE,
                   intervals=[["prefill", 4, 1., .2, .1]] +
                   [[label, n, 1., .2, .1] for n in (3, 1)
                    for label in ("proposal", "verifier", "readback", "commit")])
        totals = study.components([row]*2)
        self.assertEqual(len(totals), 27)
        self.assertEqual(sum(x["total_ms"] for x in totals if x["clock"] == "cuda_stream"), 18.)
        for change in (["proposal", 2, 1.], ["proposal", 3, -1.], ["proposal", 3, float("nan")]):
            other = deepcopy(row)
            other["intervals"][1] = change+[.2, .1]
            with self.assertRaises(ValueError):
                study.components([other])

    def test_evaluation_roundtrip(self):
        engine, prompts = system()
        states = [Script(31) for _ in prompts]
        drafts = {study.SERIAL: [None]*4, study.BASE: states, study.BATCHED: states}
        data = dict(labels=list("0123"), inputs=[x[0].tolist() for x in prompts], cap=44, eos=[32],
                    methods=list(study.METHODS), layouts={k: list(v) for k, v in study.METHODS.items()})
        checks = preflight()
        checks["warm"] = study.warmup(engine, drafts, [x[:, -1:] for x in prompts], {32}, group)
        with TemporaryDirectory() as tmp, patch("builtins.print"), patch.object(study, "ReplayClock", Clock), \
                patch.object(study, "measure", side_effect=lambda *a, **k: timed(*a, **k, sync=lambda: None)):
            folder = Path(tmp)
            study.evaluate(folder, engine, data, prompts, drafts, {32}, group)
            rows = study.read_rows(folder/"timing.jsonl")
            self.assertEqual(len(rows), 30)
            self.assertEqual(len(study.read_rows(folder/"paths.jsonl")), 15)
            checks.update(study.reconcile(folder, data, rows))
            study.validate(folder, data, rows, checks)
            self.assertEqual(checks["stats"]["changes"][-1]["changed_proposals"], 0)
            checks["components"][0]["total_ms"] += 1
            with self.assertRaises(ArithmeticError):
                study.validate(folder, data, rows, checks)
