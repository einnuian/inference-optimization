"""Check all four switches, identical trees and the complete-answer interaction."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase, mock

from test_golem_records import example, group_row
from test_golem_joint import fixture
from test_tile_graph import CpuGraphs
from training.reuse import golem_cross as c, golem_joint as joint, golem_records, packet_records
from training.reuse.packet_layout import CAPACITY, shapes


def factorial(*, wide=False):
    data, rows, paths = example()
    methods = ["serial", "base", "batched", "tiles", "both"]
    renamed = dict(tiles="base", both="batched")
    if wide:
        methods.extend(("wide", "widegroup"))
        renamed.update(wide="base", widegroup="batched")
    data = dict(data, methods=methods, layouts={**data["layouts"], **{m: [32, True] for m in renamed}})
    timed, replay = [], []
    for rep, order, group, name in packet_records.sequence(data["labels"], methods):
        old = renamed.get(name, name)
        row = next(r for r in rows if (r["repeat"], r["indices"], r["method"]) == (rep, group, old))
        timed.append(dict(deepcopy(row), order=order, method=name))
        if not rep:
            audit = next(r for r in paths if r["method"] == old and r["indices"] == group)
            replay.append(dict(deepcopy(audit), method=name))
    return data, timed, replay


def check(data, rows, paths):
    return golem_records.verify(data, rows, paths, "serial", "base", "batched", interleaved=("tiles", "both"))


class Factorial(TestCase):
    def test_controls_and_draft_changes(self):
        info = check(*factorial())
        self.assertEqual(len(info["measured"]), 10)
        self.assertEqual(len(info["changes"]), 13)
        for r in info["changes"]:
            diff = r["right_method"] in ("batched", "both") and r["right_concurrency"] == 4
            same = r["left_method"] in ("batched", "both") and r["left_concurrency"] == 4
            self.assertEqual(r["changed_advances"], int(diff != same))

    def test_reject_off_path_perturbation(self):
        for name in ("tiles", "both"):
            for size in (1, 4):
                data, rows, paths = factorial()
                row = next(r for r in paths if r["method"] == name and len(r["indices"]) == size
                           and 1 in r["indices"])
                row["events"][row["indices"].index(1)][0][4][-1] = 99
                with self.assertRaises(ArithmeticError):
                    check(data, rows, paths)

    def test_missing_or_changed_method(self):
        data, rows, paths = factorial()
        with self.assertRaises(ValueError):
            check(data, rows[:-1], paths)
        group_row(rows, "both")["method"] = "tiles"
        with self.assertRaises(ValueError):
            check(data, rows, paths)

    def test_routes(self):
        base, alt, group = object(), object(), object()
        self.assertEqual(c.routes(base, alt, group), {
            c.SERIAL: (base, None), c.BASE: (base, None), c.BATCHED: (base, group),
            c.PROJECT: (alt, None), c.BOTH: (alt, group)})
        with self.assertRaises(ValueError):
            c.routes(base, base, group)

    def test_shared_capture(self):
        base = CpuGraphs(NS(linear=mock.Mock()), CAPACITY, fixed=True, owners=4, row_limit=128)
        for layout in c.golem_study.LAYOUTS:
            for blocks in shapes(base, *layout):
                base.capture(blocks)
        with mock.patch.dict("sys.modules", {"training.reuse.matmul": base.target}):
            alt = c.tile_graph.interleaved(base)
        self.assertEqual((len(base.graphs), len(alt.graphs)), (30, 15))
        for key, graph in alt.graphs.items():
            self.assertEqual(graph is base.graphs[key], len(key) <= 2)
        for i, bank in enumerate(alt.banks):
            self.assertIsNot(bank, base.banks[i])
            self.assertIs(bank.storage, base.banks[i].storage)

    def test_interaction(self):
        cells = {(m, r, 4, i): {"seconds": s + r + i/100.}
                 for m, s in ((c.BASE, 2.), (c.BATCHED, 1.7), (c.PROJECT, 1.8), (c.BOTH, 1.4))
                 for r in (0, 1) for i in range(0, 24, 4)}
        out, = c.interaction(cells, 24)
        for k, ms in (("draft_saved_ms", 300), ("verifier_saved_ms", 200),
                      ("combined_saved_ms", 600), ("extra_saved_ms", 100),
                      ("extra_low", 100), ("extra_high", 100)):
            self.assertAlmostEqual(out[k], ms)
        self.assertIsNone(c.interaction(cells, 4)[0]["extra_high"])
        with self.assertRaises(ValueError):
            c.interaction(cells, 8)

    def test_registered_arms(self):
        with TemporaryDirectory() as folder, mock.patch.object(joint, "requests", fixture):
            a = NS(root=Path(folder), study="study", cross=True, gpu="A6000")
            for count, controlled in ((4, True), (24, False)):
                data = joint.design(a, count, controlled)
                self.assertEqual(data["program"], c.PROGRAM)
                self.assertEqual(data["methods"], list(c.METHODS))
                self.assertEqual(data["native"], [] if controlled else joint.NATIVE)
                with self.assertRaises(ValueError):
                    joint.design(a, count, not controlled)

    def test_full_schedule(self):
        data, rows, paths = factorial(wide=True)
        options = dict(interleaved=("tiles", "both"), wide=("wide", "widegroup"))
        args = data, rows, paths, "serial", "base", "batched"
        info = golem_records.verify(*args, **options)
        self.assertEqual(len(info["measured"]), 14)
        self.assertEqual(len(info["changes"]), 21)
        for pair in (dict(wide=options["wide"]), dict(interleaved=options["wide"]),
                     dict(interleaved=options["wide"], wide=options["wide"])):
            with self.assertRaises(ValueError):
                golem_records.verify(*args, **pair)
        for method in options["wide"]:
            for width in (1, 4):
                bad = deepcopy(paths)
                audit = next(r for r in bad if r["method"] == method and len(r["indices"]) == width
                             and 1 in r["indices"])
                audit["events"][audit["indices"].index(1)][0][4][-1] = 99
                with self.assertRaises(ArithmeticError):
                    golem_records.verify(data, rows, bad, "serial", "base", "batched", **options)

    def test_wide_factorial(self):
        cells = {(m, r, 4, i): {"seconds": sec}
                 for m, sec in ((c.BASE, 2.), (c.BATCHED, 1.7), (c.WIDE, 1.8), (c.GROUP_WIDE, 1.6))
                 for r in (0, 1) for i in range(0, 24, 4)}
        out, = c.interaction(cells, 24, wide=True)
        self.assertAlmostEqual(out["extra_saved_ms"], -100.)
        with TemporaryDirectory() as folder, mock.patch.object(joint, "requests", fixture):
            a = NS(root=Path(folder), study="study", cross=True, wide=True, gpu="A6000")
            data = joint.design(a, 24, False)
            self.assertEqual(data["program"], c.FULL)
            self.assertEqual(data["methods"], list(c.ALL))
            self.assertEqual(data["native"], joint.NATIVE)
            with self.assertRaises(ValueError):
                joint.design(a, 4, True)
            a.cross = False
            with self.assertRaises(ValueError):
                joint.design(a, 24, False)
