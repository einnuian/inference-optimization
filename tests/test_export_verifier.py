"""Preserve timing order and reject incomplete or changed verifier measurements."""
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from training.candidate_retention import sha_file, write_json
from training.native_export_contract import TARGET
from training.reuse.artifacts import PANEL, read
from training.reuse.export_verifier import write
from training.reuse.paired import export
from training.reuse.verify_latency import order, POLICIES, SCHEMES
from training.reuse.verify_requests import METHODS, plan, summarize


class ExportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        source = read(PANEL)["rows"]
        self.labels = [source[3*i]["id"] for i in range(10)]
        self.warm = [x["id"] for x in source[-2:]]

    def output(self, methods, **fields):
        answers = {label:[dict(scheme=s, policy=p, output="1"*64, trace="2"*64) for s, p in methods]
                   for label in self.warm}
        path = self.folder/"checks.json"
        write_json(path, dict(linear=[1]*20, answers=answers))
        meta = dict(identity=dict(target=TARGET, slurm="11", uuid="private"),
                    checks=sha_file(path), **fields)
        write_json(self.folder/"complete.json", meta)
        stream = io.StringIO()
        write(self.folder, stream)
        self.assertNotIn("private", stream.getvalue())
        self.assertNotIn(self.labels[0], stream.getvalue())
        return list(csv.DictReader(io.StringIO(stream.getvalue())))

    def test_complete_requests(self):
        rows = [dict(prompt=k, repeat=r, scheme=s, policy=p, length=5, output="3"*64, stopped=True,
                     seconds=.1, trace="4"*64, rounds=4 if p=="serial" else 1,
                     accepted=0 if p=="serial" else 3) for r, k, s, p in plan(self.labels)]
        path = self.folder/"requests.jsonl"
        path.write_text("".join(json.dumps(x)+"\n" for x in rows))
        fields = dict(labels=self.labels, sha256=sha_file(path), files={})
        for key, values in zip(("totals","comparisons"), summarize(rows, self.labels), strict=True):
            table = self.folder/(key+".csv")
            table.write_text(export(values))
            fields["files"][key] = sha_file(table)
        public = self.output(METHODS, **fields)
        self.assertEqual(len(public), 320)
        self.assertEqual([int(r["order"]) for r in public], list(range(16))*20)
        self.assertEqual([r["prompt"] for r in public[::16]], list(map(str, (*range(1,11), *range(10,0,-1)))))
        with self.assertRaises(ValueError):
            self.output(METHODS, **(fields|dict(sha256="invalid")))
        table.write_text("changed")
        with self.assertRaises(ValueError):
            self.output(METHODS, **fields)

    def test_event_order_and_medians(self):
        methods = [(s,p) for s in SCHEMES for p in POLICIES]
        times = [{s:i+1. for s in SCHEMES} for i in range(6)]
        rows = [dict(prompt=label, policy=p, length=40, timing_ms=times,
                     medians_ms={s:3.5 for s in SCHEMES}, order=order(SCHEMES))
                for label in self.labels[:6] for p in POLICIES]
        public = self.output(methods, results=rows, replays_per_event=5)
        self.assertEqual(len(public), 324)
        self.assertEqual([x["scheme"] for x in public[:18]], [s for seq in order(SCHEMES) for s in seq])
        rows[0]["medians_ms"]["original"] = 4.
        with self.assertRaises(ValueError):
            self.output(methods, results=rows, replays_per_event=5)
