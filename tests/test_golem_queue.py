"""Reconstruct the joint queue results from five simulated process receipts."""
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

from training.candidate_retention import sha_file, write_json
from training.reuse import golem_joint as joint, golem_queue as queue
from training.reuse import golem_study as study
from training.reuse.artifacts import digest, read
from training.reuse.golem_queue_native import warmups


def panel(root, study, count, profile, *, mirrored):
    return dict(count=count, profile=profile, mirrored=mirrored, workload="gsm8k", cap=queue.CAP,
                paths=dict(target=str(root/joint.TARGET), dspine="/released/dspine"), overlap="b"*64,
                labels=[str(i) for i in range(8, 32)], inputs=[[i] for i in range(24)],
                eos=[99], warm=[[61], [62]])


def native(prompts):
    n = len(prompts)
    return dict(inputs=digest(prompts), ids=[[99] for _ in prompts], seconds=1.,
                internal_first=[None]*n, internal_elapsed=[.5]*n,
                usage=[dict(rounds=0, proposed=0, accepted=0) for _ in prompts])


def children(out, data):
    from test_golem_queue_controlled import fixture
    for j, (method, phase) in enumerate(queue.order(data)):
        dest = out/method
        info = dict(method=method, phase=phase, begin_ns=(10_000*j+1)*10**9,
                    end_ns=(10_000*j+9_000)*10**9, memory=48,
                    gpu=joint.GPUS["L40"], uuid="card", driver="5", host="node", slurm="1",
                    target=joint.TARGET, release=out.parent.name, requests=digest(data))
        if method == "controlled":
            dest.mkdir()
            write_json(dest/"requests.json", data)
            _, checks = fixture(dest, data)
        else:
            dest = dest/f"phase-{phase}"
            dest.mkdir(parents=True)
            info.update(packages=queue.SGL_PACKAGES, plugin=joint.PLUGIN, kernel_sha="a"*64,
                        options=joint.sgl_options(method.split("/")[1], data["paths"]))
            checks = list(map(native, warmups(data["warm"])))
            indices = data["waves"][phase]
            result = native([data["inputs"][i] for i in indices])
            row = dict(method=method, phase=phase, indices=indices, **result)
            (dest/"timing.jsonl").write_text(json.dumps(row)+"\n")
        write_json(dest/"checks.json", checks)
        write_json(dest/"complete.json", dict(identity=info, checks=sha_file(dest/"checks.json"),
                                              sha256=sha_file(dest/"timing.jsonl")))


class QueueComparison(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.args = SimpleNamespace(root=root/"scratch", study=root/"panel", out=root/("a"*40)/"run",
                                    profile=queue.PROFILE, count=24, mirrored=True, gpu="L40", action="score")
        self.enterContext(mock.patch.object(joint, "requests", panel))
        self.enterContext(mock.patch("builtins.print"))

    def test_launcher(self):
        script = Path(queue.__file__).with_name("native.sbatch")
        subprocess.run(["bash", "-n", script], check=True)
        parser = script.read_text().split('test -s "$panel/panel.json"')[0]+'\necho "$program:$design"\n'
        folder = self.args.root.parent
        (folder/"sha256").write_text("fixture")
        for profile, count, flags, kernel, valid in (
                (queue.PROFILE, "24", ["--mirrored"], [folder], True),
                (queue.PROFILE, "24", [], [folder], False),
                (queue.PROFILE, "24", ["--mirrored"], [], False),
                (queue.PROFILE, "4", ["--mirrored"], [folder], False),
                (queue.PROFILE, "192", ["--mirrored"], [folder], False),
                ("joint", "24", ["--mirrored"], [folder], False)):
            result = subprocess.run(["bash", "-c", parser, "bash", "--golem-queue", *flags,
                                     profile, count, folder, *kernel], capture_output=True, text=True)
            self.assertEqual(result.returncode == 0, valid, result.stderr)
            if valid:
                self.assertEqual(result.stdout.strip(), "golem_queue:golem-queue")

    def test_plan(self):
        a = self.args
        for field, value in (("count", 4), ("count", 192), ("profile", "joint"),
                             ("gpu", "H100"), ("mirrored", False)):
            with mock.patch.object(a, field, value), self.assertRaises(ValueError):
                queue.prepare(a)
        for field, value in (("labels", list(map(str, range(24)))), ("inputs", [[1]]*24), ("cap", 128)):
            with mock.patch.object(joint, "requests", return_value={
                    **panel(a.root, a.study, 24, queue.PROFILE, mirrored=True), field: value}), self.assertRaises(ValueError):
                queue.prepare(a)
        queue.prepare(a)
        data = read(a.out/"requests.json")
        self.assertEqual(data["waves"], [list(range(24)), list(range(23, -1, -1))])
        self.assertEqual(data["controlled_order"], [list(study.METHODS), list(reversed(study.METHODS))])
        self.assertEqual((a.out/"schedule.tsv").read_text().splitlines(), [
            "sglang/target\t0", "sglang/dspine\t0", "controlled\t-",
            "sglang/dspine\t1", "sglang/target\t1"])

    def test_worker_checks_the_frozen_plan_before_inference(self):
        a = self.args
        queue.prepare(a)
        data = read(a.out/"requests.json")
        argv = ["--root", str(a.root), "--out", str(a.out), "--study", str(a.study), "--gpu", a.gpu,
                "--plan-sha", digest(data)]
        with mock.patch.dict("os.environ", SLURM_JOB_ID="1", REUSE_COMMIT=a.out.parent.name), \
                mock.patch("training.reuse.golem_queue_native.run") as native_run, \
                mock.patch("training.reuse.golem_queue_controlled.run") as controlled_run, \
                mock.patch("sys.stderr"):
            for key, value in (("labels", ["8"]*24), ("inputs", [[44], *data["inputs"][1:]])):
                (a.out/"requests.json").write_text(json.dumps({**data, key: value}))
                with self.assertRaises(SystemExit):
                    queue.main(["engine", *argv, "--method", "sglang/target", "--phase", "0"])
                with self.assertRaises(SystemExit):
                    queue.main(["controlled", *argv])
            native_run.assert_not_called()
            controlled_run.assert_not_called()
            (a.out/"requests.json").write_text(json.dumps(data))
            queue.main(["engine", *argv, "--method", "sglang/target", "--phase", "0"])
            queue.main(["controlled", *argv])
            native_run.assert_called_once()
            controlled_run.assert_called_once()

    def test_replay(self):
        a = self.args
        queue.prepare(a)
        children(a.out, read(a.out/"requests.json"))
        items = [SimpleNamespace(index=i, gold=i) for i in range(32)]
        with mock.patch("transformers.AutoTokenizer.from_pretrained") as load, \
                mock.patch.object(queue, "verified", return_value=items), \
                mock.patch.object(queue, "grade", side_effect=lambda tok, ids, eos, gold, cap:
                                  "correct" if gold >= 8 else "wrong") as grade:
            queue.score(a)
            self.assertEqual({c.args[3] for c in grade.call_args_list}, set(range(8, 32)))
            self.assertEqual(len(read(a.out/"complete.json")["children"]), 5)
            original = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in a.out.rglob("*") if p.is_file()}
            a.root = a.out.parent/"persistent"
            a.action = "verify"
            queue.score(a)
            self.assertEqual(load.call_args.args[0], str(a.root/joint.TARGET))
            self.assertEqual(original, {p: (p.stat().st_mtime_ns, p.read_bytes())
                                        for p in a.out.rglob("*") if p.is_file()})
            for name in ("totals.csv", "comparisons.csv", "controlled/paths.jsonl",
                         "sglang/dspine/phase-1/timing.jsonl", "schedule.tsv"):
                path = a.out/name
                path.write_bytes(original[path][1]+b"\n")
                with self.subTest(file=name), self.assertRaises(ValueError):
                    queue.score(a)
                path.write_bytes(original[path][1])
            path = a.out/"sglang/dspine/phase-0/complete.json"
            for update in (dict(uuid="other"), dict(begin_ns=2), dict(phase=False),
                           dict(end_ns=10_002*10**9),
                           dict(packages={"sglang": "different"}), dict(kernel_sha="b"*64),
                           dict(options=dict(max_running_requests=2))):
                changed = json.loads(original[path][1])
                changed["identity"].update(update)
                path.write_text(json.dumps(changed))
                with self.subTest(change=update), self.assertRaises(ValueError):
                    queue.score(a)
