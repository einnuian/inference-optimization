"""Exercise registration, process ownership and replay with CPU fixtures."""
import csv
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

from training.reuse import golem_joint as j, golem_study as study
from training.reuse.group_native import order, warmups
from training.reuse.packet_records import record, sequence


def fixture(root, study, count, profile, *, mirrored):
    return dict(count=count, labels=list(map(str, range(count))), profile=profile, mirrored=mirrored,
                paths=dict(target=str(root/j.TARGET), dspine="/released/dspine"),
                inputs=[[i] for i in range(count)], eos=[99], warm=[[5], [6]], cap=16)


def generated(method, inputs):
    n = len(inputs)
    result = dict(ids=[[99] for _ in inputs], seconds=1.)
    if method in j.NATIVE:
        if method == "sglang/dspine" and inputs == [[0]]:
            result["ids"][0] = [98, 99]
        result.update(inputs=j.digest(inputs), internal_first=[None]*n, internal_elapsed=[.9]*n,
                      usage=[dict(rounds=1, proposed=15, accepted=0) if len(ids) == 2
                             else dict(rounds=0, proposed=0, accepted=0) for ids in result["ids"]])
    else:
        result.update(first=[.1]*n, ready=[.9]*n, calls=0, steps=[[] for _ in inputs])
    return result


def children(out, data):
    for index, (name, phase) in enumerate(j.order(data)):
        folder = out/name
        info = dict(method=name, phase=phase, begin_ns=index*10+1, end_ns=index*10+2, memory=48,
                    gpu=j.GPUS["L40"], uuid="abc", driver="5", host="node", slurm="1",
                    target=j.TARGET, release=out.parent.name, requests=j.digest(data))
        if name == "controlled":
            folder.mkdir()
            j.write_json(folder/"requests.json", data)
            keys = sequence(data["labels"], data["methods"])
            checks = {}
        else:
            folder = folder/f"phase-{phase}"
            folder.mkdir(parents=True)
            info.update(packages={"sglang": "0.5.20"}, plugin=j.PLUGIN, kernel_sha="a"*64,
                        options=j.sgl_options(name.split("/")[1], data["paths"]))
            keys = order(data, name, phase)
            checks = [generated(name, prompts) for prompts in warmups(data["warm"])]
        with (folder/"timing.jsonl").open("x") as stream:
            for key in keys:
                prompts = [data["inputs"][i] for i in key[2]]
                print(json.dumps(record(data, key, generated(key[3], prompts))), file=stream)
        if name == "controlled":
            rows = study.read_rows(folder/"timing.jsonl")
            with (folder/"paths.jsonl").open("x") as stream:
                for row in rows:
                    if row["repeat"] == 0:
                        audit = dict(method=row["method"], indices=row["indices"], ids=row["ids"],
                                     events=row["steps"], intervals=[["prefill", len(row["indices"]), 1., 1., .1]])
                        print(json.dumps(audit), file=stream)
            checks = study.reconcile(folder, data, rows)
        j.write_json(folder/"checks.json", checks)
        j.write_json(folder/"complete.json", dict(identity=info, checks=j.sha_file(folder/"checks.json"),
                                                 sha256=j.sha_file(folder/"timing.jsonl")))


class GolemJoint(TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(study, "validate_checks"))
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.args = SimpleNamespace(out=root/"release"/"run", root=root/"scratch", study=root/"panel",
                                    profile=j.PROFILE, mirrored=True, gpu="L40", action="score",
                                    count=4, controlled_only=False)
        self.enterContext(mock.patch.object(j, "requests", fixture))

    def test_launch_options(self):
        script = Path(j.__file__).with_name("native.sbatch")
        subprocess.run(["bash", "-n", script], check=True)
        parser = script.read_text().split('test -s "$panel/panel.json"')[0]+'\necho "$program:$design"\n'
        folder = self.args.root.parent
        (folder/"sha256").write_text("fixture")
        for mode, flags, count, kernel, valid in (
                ("--golem", ["--mirrored"], "4", [folder], True),
                ("--golem-cross", ["--mirrored"], "24", [folder], True),
                ("--golem-six", ["--mirrored"], "24", [folder], True),
                ("--golem-six", ["--mirrored"], "4", [folder], False),
                ("--golem-six", ["--mirrored"], "24", [], False),
                ("--golem-cross-only", ["--mirrored"], "4", [], True),
                ("--golem-cross", ["--mirrored"], "4", [folder], False),
                ("--golem-cross-only", ["--mirrored"], "24", [], False),
                ("--golem-cross", ["--mirrored"], "24", [], False),
                ("--golem-only", ["--mirrored"], "24", [], True),
                ("--golem", [], "4", [folder], False),
                ("--golem", ["--mirrored"], "8", [folder], False),
                ("--golem", ["--mirrored"], "24", [], False),
                ("--golem-only", ["--mirrored"], "4", [folder], False)):
            result = subprocess.run(["bash", "-c", parser, "bash", mode, *flags, j.PROFILE, count, folder, *kernel],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode == 0, valid, result.stderr)
            if valid:
                self.assertEqual(result.stdout.strip(), "golem_joint:"+mode[2:])

    def test_registration(self):
        a = self.args
        for field, value in (("count", 8), ("gpu", "H100"), ("gpu", "H100-PCIe"),
                             ("mirrored", False), ("profile", "joint")):
            with mock.patch.object(a, field, value), self.assertRaises(ValueError):
                j.prepare(a)
        a.count = 24
        j.prepare(a)
        self.assertEqual((a.out/"schedule.tsv").read_text().splitlines(), [
            "sglang/target\t0", "sglang/dspine\t0", "controlled\t-",
            "sglang/dspine\t1", "sglang/target\t1"])
        self.assertEqual(j.read(a.out/"requests.json")["layouts"][study.BATCHED], [32, True])

    def replay(self, only):
        a = self.args
        a.controlled_only = only
        j.prepare(a)
        data = j.read(a.out/"requests.json")
        children(a.out, data)
        items = [SimpleNamespace(index=i, gold=i) for i in range(32)]
        with mock.patch("transformers.AutoTokenizer.from_pretrained") as load, \
                mock.patch.object(j, "verified", return_value=items), \
                mock.patch.object(j, "grade", side_effect=lambda tok, ids, *args: "correct" if ids == [99] else "wrong"):
            j.score(a)
            original = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in a.out.rglob("*") if p.is_file()}
            a.root = a.out.parent/"persistent"
            a.action = "verify"
            j.score(a)
            self.assertEqual(load.call_args.args[0], str(a.root/j.TARGET))
            self.assertEqual(original, {p: (p.stat().st_mtime_ns, p.read_bytes())
                                        for p in a.out.rglob("*") if p.is_file()})
            with (a.out/"schedule.tsv").open("a") as stream:
                stream.write("controlled\t-\n")
            with self.assertRaisesRegex(ValueError, "schedule"):
                j.score(a)
        return list(csv.DictReader((a.out/"totals.csv").read_text().splitlines()))

    def test_controlled_only(self):
        rows = self.replay(True)
        self.assertEqual([r["method"] for r in rows], list(study.METHODS)*2)
        self.assertEqual(len((self.args.out/"comparisons.csv").read_text().splitlines()), 7)

    def test_native_parity(self):
        rows = self.replay(False)
        self.assertEqual((rows[4]["equal_target"], rows[4]["lost"], rows[9]["equal_single"]), ("6", "2", "6"))
        self.assertEqual(len((self.args.out/"comparisons.csv").read_text().splitlines()), 13)

    def test_changed_evidence(self):
        a = self.args
        j.prepare(a)
        data = j.read(a.out/"requests.json")
        children(a.out, data)
        path = a.out/"sglang/dspine/phase-1/complete.json"
        receipt = j.read(path)
        for field, value in (("uuid", "other"), ("begin_ns", 1), ("options", {}), ("kernel_sha", "b"*64)):
            j.write_json(path, dict(receipt, identity=dict(receipt["identity"], **{field: value})))
            with self.assertRaises(ValueError):
                j.collect(a, data)
        j.write_json(path, receipt)
        (a.out/"controlled/checks.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "checks"):
            j.collect(a, data)
