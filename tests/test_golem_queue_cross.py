"""Replay the two draft schedules and three verifier grids over changing queue membership."""
from copy import deepcopy
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase, mock

from test_golem_queue import panel
from test_golem_queue_controlled import plan, qualified
import test_golem_queue_metrics as metrics
from test_golem_study import group
from test_tile_graph import CpuGraphs
from training.reuse import golem_cross as cross, golem_joint, golem_queue as queue
from training.reuse import golem_queue_controlled as control, golem_queue_metrics as cost
from training.reuse.golem_study import read_rows
from training.reuse.packet_layout import CAPACITY, shapes
from training.reuse.pilot import append


def crossed():
    data = plan()
    arms = cross.ALL
    data.update(program=queue.CROSSED, methods=list(arms), layouts={k: list(v) for k, v in arms.items()},
                controlled_order=[list(arms), list(reversed(arms))])
    return data


def setup(data):
    engine = CpuGraphs(NS(linear=mock.Mock()), CAPACITY, fixed=True, owners=4, row_limit=128)
    for layout in cross.golem_study.LAYOUTS:
        for blocks in shapes(engine, *layout):
            engine.capture(blocks)
    drafts = {name: object() for name in cross.golem_study.METHODS}
    checks = qualified([[100+i, 32] for i in range(4)])
    records = dict(products=checks["products"], groups=[row for row in checks["groups"] if row["routed"]],
                   warm={k: checks["warm"][k] for k in (cross.BASE, cross.BATCHED)})
    with (mock.patch.dict("sys.modules", {"training.reuse.matmul": engine.target}),
          mock.patch.object(cross, "qualification", side_effect=lambda *args: deepcopy(records))):
        routes = cross.qualify(engine, drafts, group, [], set(), checks, include_wide=True)
    return engine, drafts, routes, checks


class CrossQueue(TestCase):
    def test_setup(self):
        data = crossed()
        engine, drafts, routes, checks = setup(data)
        self.assertEqual(list(routes), list(cross.ALL))
        self.assertEqual(len({id(e) for e, g in routes.values()}), 3)
        for name, (verifier, selected) in routes.items():
            self.assertIs(selected, group if cross.SOURCE[name] == cross.BATCHED else None)
            self.assertIs(drafts[name], drafts[cross.SOURCE[name]])
            if name in (cross.PROJECT, cross.BOTH, cross.WIDE, cross.GROUP_WIDE):
                flag = "wide" if name in (cross.WIDE, cross.GROUP_WIDE) else "interleave"
                self.assertEqual(verifier.banks[0].linear.keywords, {flag: True})
                for key, graph in verifier.graphs.items():
                    self.assertEqual(graph is engine.graphs[key], len(key) <= 2)
        for key in ("wide", "interleaved"):
            changed = deepcopy(checks)
            changed[key]["warm"][cross.BASE]["ids"] = "9"*64
            with self.assertRaises(ArithmeticError):
                cross.validate_checks(changed, include_wide=True)

    def test_schedule(self):
        data = crossed()
        self.assertEqual(len(control.schedule(data)), 14)
        with self.assertRaises(ValueError):
            control.schedule(dict(data, program=queue.PROGRAM))
        with self.assertRaises(ValueError):
            control.schedule(dict(data, program="changed"))
        with self.assertRaises(ValueError):
            control.decode(None, data, [0], {}, {32}, group, cross.BASE, 0, [0], 2, False)

    def test_process_and_replay(self):
        from test_golem_queue_controlled import synthetic
        data = crossed()
        engine, drafts, routes, checks = setup(data)
        temp = Path(self.enterContext(TemporaryDirectory()))
        calls = []
        def fake(verifier, inputs, states, mode, widths, cap, eos, *, audit, group):
            calls.append((verifier, group, states))
            return synthetic(data, inputs, widths, audit)
        with mock.patch.object(control.queue_decode, "run", fake), mock.patch("builtins.print"):
            checks["queue_warm"] = control.warmup(engine, data, list(range(4)), drafts, {32}, group, routes)
            control.evaluate(temp, engine, data, list(range(24)), drafts, {32}, group, routes)
        wave = list(cross.ALL)+list(reversed(cross.ALL))
        sequence = list(cross.ALL) + wave + [cross.SERIAL]*24 + wave
        self.assertEqual(calls, [(*routes[m], drafts[m]) for m in sequence])
        rows = read_rows(temp/"timing.jsonl")
        checks.update(control.reconcile(temp, data, rows))
        control.validate(temp, data, rows, checks)
        paths = read_rows(temp/"paths.jsonl")
        other = next(row for row in paths if row["method"] == cross.GROUP_WIDE)
        other["steps"][0][0][4][-1] = 1000
        with (temp/"paths.jsonl").open("w") as stream:
            for row in paths:
                append(stream, row)
        with self.assertRaisesRegex(ArithmeticError, "verifier changed"):
            control.reconcile(temp, data, rows)

    def test_grading(self):
        fixture = metrics.QueueMetrics()
        fixture.setUp()
        fixture.data.update(program=queue.CROSSED, methods=list(cross.ALL))
        for name in list(cross.ALL)[3:]:
            for phase in (0, 1):
                original = fixture.rows[cross.SOURCE[name], phase]
                fixture.rows[name, phase] = dict(original, method=name)
        result = cost.summarize(fixture.data, list(fixture.rows.values()), metrics.grade)
        self.assertEqual(len(result["totals"]), 3*9)
        self.assertEqual(len(result["comparisons"]), 3*36)
        for row in result["totals"]:
            if row["phase"] == "pooled":
                self.assertEqual(row["requests"], 48)

    def test_registered_queue(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        args = NS(out=root/("a"*40)/"run", root=root, study=root, gpu="A6000", cross=True)
        with mock.patch.object(golem_joint, "requests", panel):
            data = queue.design(args)
        self.assertEqual(data["program"], queue.CROSSED)
        self.assertEqual(len(control.schedule(data)), 14)
        self.assertEqual(data["native"], ["sglang/target", "sglang/dspine"])
        script = Path(queue.__file__).with_name("native.sbatch")
        text = script.read_text().split('test -s "$panel/panel.json"')[0]+'\necho "$program:$design"\n'
        (root/"sha256").write_text("fixture")
        for n in (24, 4, 96):
            run = subprocess.run(["bash", "-c", text, "bash", "--golem-queue-cross", "--mirrored",
                                  queue.PROFILE, str(n), root, root], text=True, capture_output=True)
            self.assertEqual(run.returncode == 0, n == 24)
            if n == 24:
                self.assertEqual(run.stdout.strip(), "golem_queue:golem-queue-cross")
