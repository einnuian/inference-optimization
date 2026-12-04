"""Validate pinned snapshot readiness, reviewed local sources, and worker recovery on CPU."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch

from training.cluster.bootstrap_teacher import acquire


HERE = Path(__file__).resolve().parents[1] / "training" / "cluster"


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.sha = "1" * 40
        self.snapshot = self.root / self.sha
        self.snapshot.mkdir()
        values = {"config.json": {"model_type": "qwen3", "vocab_size": 8},
                  "generation_config.json": {"eos_token_id": [2, 3]},
                  "tokenizer.json": {"model": {"vocab": {"a": 0}}},
                  "tokenizer_config.json": {"chat_template": "{{ messages }}"},
                  "model.safetensors.index.json": {"weight_map": {"layer": "model.safetensors"}}}
        for name, payload in values.items():
            (self.snapshot / name).write_text(json.dumps(payload))
        (self.snapshot / "model.safetensors").write_bytes(b"abc")
        self.pin_assets()

    def pin_assets(self):
        siblings = []
        for p in self.snapshot.iterdir():
            body = p.read_bytes()
            git_header = ("blob " + str(len(body)) + "\0").encode()
            lfs = {"sha256": hashlib.sha256(body).hexdigest()} if p.suffix == ".safetensors" else None
            siblings.append(types.SimpleNamespace(rfilename=p.name, size=len(body), lfs=lfs,
                                                  blob_id=hashlib.sha1(git_header + body).hexdigest()))
        self.hub = types.SimpleNamespace(model_info=lambda *a, **kw:
                                         types.SimpleNamespace(sha=self.sha, siblings=siblings))

    def check(self):
        def download(model, **args):
            self.assertEqual(args["revision"], self.sha)
            return str(self.snapshot)
        return acquire(self.root, "Qwen/Qwen3-8B", self.hub, download)

    def test_complete_verified_snapshot(self):
        self.check()
        record = json.loads((self.root / "teacher-snapshot.json").read_text())
        self.assertEqual(record["revision"], self.sha)
        self.assertEqual(len(record["verified_sha256"]), 6)

    def test_registered_snapshot_checks_bytes_without_hub_or_download(self):
        self.check()
        paths = [self.root / name for name in ("teacher-snapshot.json", "teacher-acquisition.json")]
        before = [(p.read_bytes(), p.stat().st_ino) for p in paths]
        def offline(*args, **kwargs):
            raise AssertionError("An existing verified pin and snapshot require no network access")
        self.hub.model_info = offline
        pin, cached = acquire(self.root, "Qwen/Qwen3-8B", self.hub, offline)
        self.assertEqual((pin["revision"], cached), (self.sha, str(self.snapshot)))
        self.assertEqual([(p.read_bytes(), p.stat().st_ino) for p in paths], before)
        (self.snapshot / "model.safetensors").write_bytes(b"bad")
        with self.assertRaisesRegex(RuntimeError, "digest mismatch"):
            acquire(self.root, "Qwen/Qwen3-8B", self.hub, offline)
        self.assertTrue(all(not p.exists() for p in paths))

    def test_metadata_outage_preserves_existing_receipts_and_revision(self):
        self.check()
        paths = [self.root / name for name in ("teacher-snapshot.json", "teacher-acquisition.json")]
        pin_path = self.root / "teacher-pin.json"
        for p in (pin_path,paths[0]):
            pin = json.loads(p.read_text())
            for row in pin["files"]:
                row["blob_id"] = None
            p.write_text(json.dumps(pin))
        before = [p.read_bytes() for p in paths]
        def offline(model, *, revision, **kwargs):
            self.assertEqual(revision, self.sha)
            raise ConnectionError("Hub is unavailable")
        self.hub.model_info = offline
        for missing_pin in (False, True):
            if missing_pin:
                pin_path.unlink()
            with self.assertRaises(ConnectionError):
                self.check()
            self.assertEqual([p.read_bytes() for p in paths], before)

    def test_missing_or_partial_pin_recovers_from_verified_snapshot_offline(self):
        self.check()
        p = self.root / "teacher-pin.json"
        original = json.loads(p.read_text())
        def offline(*args, **kwargs):
            raise AssertionError("The local snapshot retains complete pinned metadata")
        self.hub.model_info = offline
        for case in ("missing", "missing_blob", "missing_weight_sha"):
            if case == "missing":
                p.unlink()
            else:
                damaged = json.loads(p.read_text())
                for row in damaged["files"]:
                    if case == "missing_blob" and row["name"] == "tokenizer.json":
                        row["blob_id"] = None
                    if case == "missing_weight_sha" and row["name"] == "model.safetensors":
                        row["sha256"] = None
                p.write_text(json.dumps(damaged))
            acquire(self.root, "Qwen/Qwen3-8B", self.hub, offline)
            self.assertEqual(json.loads(p.read_text()), original)

    def test_missing_snapshot_receipt_recovers_from_acquisition_without_download(self):
        self.check()
        path = self.root / "teacher-snapshot.json"
        before = path.read_bytes()
        path.unlink()
        def offline(*args, **kwargs):
            raise AssertionError("The acquisition receipt still registers the local snapshot")
        self.hub.model_info = offline
        acquire(self.root, "Qwen/Qwen3-8B", self.hub, offline)
        self.assertEqual(path.read_bytes(), before)

    def test_corruption_revokes_previous_readiness(self):
        self.check()
        (self.snapshot / "model.safetensors").write_bytes(b"bad")
        with self.assertRaisesRegex(RuntimeError, "digest mismatch"):
            self.check()
        for p in ("teacher-snapshot.json", "teacher-acquisition.json"):
            self.assertFalse((self.root / p).exists())

    def test_tokenizer_configuration_checksum(self):
        p = self.snapshot / "tokenizer_config.json"
        p.write_bytes(p.read_bytes().replace(b"messages", b"brokenxx"))
        with self.assertRaisesRegex(RuntimeError, "digest mismatch"):
            self.check()

    def test_missing_tokenizer_and_weight_shards(self):
        for name in ("tokenizer.json", "model.safetensors"):
            p = self.snapshot / name
            saved = p.read_bytes()
            p.unlink()
            with self.assertRaisesRegex(RuntimeError, "Missing pinned asset"):
                self.check()
            p.write_bytes(saved)

    def test_unlisted_index_reference(self):
        (self.snapshot / "model.safetensors.index.json").write_text('{"weight_map":{"q":"absent.safetensors"}}')
        self.pin_assets()
        with self.assertRaisesRegex(RuntimeError, "index and verified shards differ"):
            self.check()

    def test_migration_refetches_same_revision(self):
        self.check()
        for name in ("teacher-pin.json","teacher-snapshot.json"):
            p = self.root / name
            pin = json.loads(p.read_text())
            for row in pin["files"]:
                del row["blob_id"]
            p.write_text(json.dumps(pin))
        info = self.hub.model_info()
        calls = []
        def refresh(model, **kwargs):
            calls.append(kwargs["revision"])
            return info
        self.hub.model_info = refresh
        self.check()
        self.assertEqual(calls, [self.sha])


class WorkerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.queue = self.root / "queue"
        self.queue.mkdir()

    def enqueue(self, body, name="probe", *, args=(), resume=None, review="passed", extra=None):
        script = self.root / f"{name}.py"
        script.write_text(body)
        argv = [sys.executable, str(script)]
        req = {"id": name, "reviewer": "gpt-6.2-astra", "review_status": review,
               "source_hashes": {str(script): hashlib.sha256(script.read_bytes()).hexdigest()},
               "argv": argv + list(args), "cwd": str(self.root)}
        if resume is not None:
            req["resume_argv"] = argv + list(resume)
        if extra:
            req.update(extra)
        (self.queue / f"{name}.ready.json").write_text(json.dumps(req))
        return script

    def start(self, job="one", lane="gpu"):
        return subprocess.Popen([sys.executable, str(HERE / "job_worker.py"), "--root", str(self.root),
                                 "--idle-seconds", "0", "--lane",lane], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                env=dict(os.environ, SLURM_JOB_ID=job))

    def result(self, name="probe"):
        return json.loads((self.queue / f"{name}.result.json").read_text())

    def wait_for(self, filename):
        end = time.monotonic() + 6
        while not (self.root / filename).exists() and time.monotonic() < end:
            time.sleep(.015)
        self.assertTrue((self.root / filename).exists(), filename)

    def test_rejects_pending_and_changed_source(self):
        self.enqueue("raise RuntimeError('should not run')", name="a", review="pending")
        self.enqueue("pass", name="b").write_text("# changed")
        self.assertEqual(self.start().wait(timeout=8), 1)
        self.assertIn("required Astra review", self.result("a")["error"])
        self.assertIn("source has changed", self.result("b")["error"])
        self.assertEqual(self.start().wait(timeout=8), 0)

    def edge(self, name):
        from training.cluster.queue_dependencies import request_digest
        req = json.loads((self.queue/(name+".ready.json")).read_text())
        return {"id":name,"request_sha256":request_digest(req)}

    def test_checked_cpu_predecessor_and_immediate_priority_rescan(self):
        receipt = {"path":"audit.json","fields":{"specific.status":"passed"}}
        self.enqueue("from pathlib import Path\nPath('audit.json').write_text('{\x22specific\x22:{\x22status\x22:\x22passed\x22}}')",
                     "cpu-audit",extra={"lane":"cpu","produces":[receipt]})
        cpu = self.edge("cpu-audit")
        self.enqueue("from pathlib import Path\nwith Path('order').open('a') as f: f.write('K')","001")
        kernel = self.edge("001")
        self.enqueue("from pathlib import Path\nwith Path('order').open('a') as f: f.write('P')","pilot",
                     extra={"requires_units":[cpu,kernel],"requires_files":[receipt],"priority":10})
        self.enqueue("from pathlib import Path\nwith Path('order').open('a') as f: f.write('B')","020")
        self.assertEqual(self.start(lane="cpu").wait(timeout=8),0)
        self.assertFalse((self.root/"order").exists())
        self.assertIn("audit.json",self.result("cpu-audit")["outputs"])
        self.assertEqual(self.start().wait(timeout=8),0)
        self.assertEqual((self.root/"order").read_text(),"KPB")

    def test_pending_file_then_terminal_failure_and_independent_success(self):
        self.enqueue("raise RuntimeError('fixture')","first",extra={"prerequisites":["operator-input.json"]})
        self.enqueue("raise AssertionError('must not run')","child",extra={"requires_units":[self.edge("first")]})
        self.enqueue("pass","independent")
        self.assertEqual(self.start().wait(timeout=8),0)
        self.assertFalse((self.queue/"first.result.json").exists())
        self.assertFalse((self.queue/"child.result.json").exists())
        (self.root/"operator-input.json").write_text("{}")
        self.assertEqual(self.start().wait(timeout=8),1)
        self.assertEqual(self.result("first")["state"],"failed")
        self.assertEqual(self.result("child")["state"],"blocked")
        self.assertEqual(self.result("independent")["state"],"complete")

    def test_legacy_prerequisite_receipts_pin_file_bytes(self):
        (self.root/"signed.json").write_text("different")
        self.enqueue("raise AssertionError('must not launch')","legacy",
                     extra={"prerequisites":["signed.json"],"prerequisite_receipts":{"signed.json":"0"*64}})
        self.assertEqual(self.start().wait(timeout=8),1)
        self.assertEqual(self.result("legacy")["state"],"blocked")

    def test_interrupted_producer_blocks_the_consumer_until_success(self):
        self.enqueue("import sys\nfrom pathlib import Path\n"
                     "if sys.argv[-1]!='resume': sys.exit(75)\nPath('done').write_text('ok')",
                     "producer",resume=["resume"],extra={"produces":[{"path":"done"}]})
        self.enqueue("from pathlib import Path\nassert Path('done').read_text()=='ok'","child",
                     extra={"priority":10,"requires_units":[self.edge("producer")]})
        self.assertEqual(self.start().wait(timeout=8),75)
        self.assertFalse((self.queue/"child.result.json").exists())
        self.assertEqual(self.start().wait(timeout=8),0)
        self.assertEqual(self.result("producer")["attempt"],2)
        self.assertEqual(self.result("child")["state"],"complete")

    def test_worker_yields_short_allocation_without_starting_accumulation(self):
        (self.root/"timing.json").write_text('{"status":"passed","updates":[{"seconds":5}]}')
        self.enqueue("from pathlib import Path\nPath('durable').touch()","optimizer",extra={
            "min_remaining_seconds":3600,"walltime_estimates":[{"path":"timing.json",
            "field":"updates.0.seconds","multiplier":1024,"padding_seconds":600}]})
        self.enqueue("pass","independent")
        with patch.dict(os.environ,{"SLURM_JOB_END_TIME":str(int(time.time())+5000)}):
            self.assertEqual(self.start().wait(timeout=8),0)
        self.assertTrue((self.queue/"optimizer.ready.json").exists())
        self.assertFalse((self.root/"durable").exists())
        self.assertEqual(self.result("independent")["state"],"complete")
        with patch.dict(os.environ,{"SLURM_JOB_END_TIME":str(int(time.time())+6000)}):
            self.assertEqual(self.start().wait(timeout=8),0)
        self.assertTrue((self.root/"durable").exists())

    def test_mutated_output_or_predecessor_and_missing_output_fail_closed(self):
        self.enqueue("from pathlib import Path\nPath('out').write_text('abc')","producer",
                     extra={"lane":"cpu","produces":[{"path":"out"}]})
        edge=self.edge("producer")
        self.enqueue("pass","consumer",extra={"requires_units":[edge]})
        self.enqueue("pass","foreign",extra={"requires_units":[{**edge,"request_sha256":"a"*64}]})
        self.enqueue("pass","missing",extra={"produces":[{"path":"absent.json"}]})
        self.assertEqual(self.start(lane="cpu").wait(timeout=8),0)
        (self.root/"out").write_text("def")
        self.assertEqual(self.start().wait(timeout=8),1)
        self.assertEqual(self.result("consumer")["state"],"blocked")
        self.assertEqual(self.result("foreign")["state"],"blocked")
        self.assertEqual(self.result("missing")["state"],"failed")

    def test_concurrent_storage_reservation_and_release(self):
        stat=os.statvfs(self.root)
        amount=stat.f_bavail*stat.f_frsize*3//4
        script="import time\nfrom pathlib import Path\nwith Path('busy').open('x'): time.sleep(.25)\nPath('busy').unlink()"
        for name in ("a","b"):
            self.enqueue(script,name,extra={"min_free_bytes":amount})
        a,b=self.start("a"),self.start("b")
        self.assertEqual((a.wait(timeout=8),b.wait(timeout=8)),(0,0))
        self.assertEqual([self.result(n)["state"] for n in ("a","b")],["complete","complete"])

    def test_requires_entrypoint_import_and_resume_hashes(self):
        self.enqueue("pass", name="unchecked", extra={"source_hashes": {}})
        self.assertEqual(self.start().wait(timeout=8), 1)
        self.assertIn("source hashes", self.result("unchecked")["error"])
        (self.root / "dependency.py").write_text("value=42")
        self.enqueue("import dependency", name="missing")
        self.assertEqual(self.start().wait(timeout=8), 1)
        self.assertIn("Unhashed local import", self.result("missing")["error"])
        self.enqueue("pass", name="unhashed_resume", extra={"resume_argv": [sys.executable,
                                                                             str(self.root / "dependency.py")]})
        self.assertEqual(self.start().wait(timeout=8), 1)
        self.assertIn("Unhashed entrypoint", self.result("unhashed_resume")["error"])

    def test_module_entrypoint_with_relative_import(self):
        folder = self.root / "training"
        folder.mkdir()
        main = folder / "example.py"
        helper = folder / "helper.py"
        helper.write_text("value='ok'")
        main.write_text("from .helper import value\nfrom pathlib import Path\nPath('done').write_text(value)")
        self.enqueue("pass", extra={"argv": [sys.executable, "-m", "training.example"],
                                    "source_hashes": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                                      for p in (main, helper)}})
        self.assertEqual(self.start().wait(timeout=8), 0)
        self.assertEqual((self.root / "done").read_text(), "ok")

    def test_two_workers_execute_each_task_once(self):
        for n in range(6):
            self.enqueue("import os,time\nfrom pathlib import Path\n"
                         f"with Path('visits').open('a') as f: print({n}, os.environ['SLURM_JOB_ID'],file=f)\n"
                         "time.sleep(.08)", name=f"task-{n}")
        a, b = self.start("a"), self.start("b")
        self.assertEqual((a.wait(timeout=8), b.wait(timeout=8)), (0, 0))
        rows = [v.split() for v in (self.root / "visits").read_text().splitlines()]
        self.assertEqual(sorted(int(r[0]) for r in rows), list(range(6)))
        self.assertEqual({r[1] for r in rows}, {"a", "b"})

    def test_sigusr1_checkpoint_resume(self):
        self.enqueue("import signal,sys,time\nfrom pathlib import Path\n"
                     "def checkpoint(*_):\n Path('checkpoint').write_text('saved')\n raise SystemExit(75)\n"
                     "if sys.argv[-1]=='resume':\n assert Path('checkpoint').read_text()=='saved'\n"
                     "else:\n signal.signal(signal.SIGUSR1,checkpoint)\n Path('started').touch()\n time.sleep(8)",
                     resume=["resume"])
        worker = self.start("first")
        self.wait_for("started")
        worker.send_signal(signal.SIGUSR1)
        self.assertEqual(worker.wait(timeout=8), 75)
        self.assertEqual(self.result()["state"], "interrupted")
        self.assertTrue((self.queue / "probe.active.json").exists())
        self.assertEqual(self.start("second").wait(timeout=8), 0)
        self.assertEqual((self.result()["attempt"], self.result()["job_id"]), (2, "second"))
        self.assertEqual(self.result()["argv"][-1], "resume")
        self.assertTrue((self.queue / "probe.finished.json").exists())

    def test_restarts_initial_argv_before_resume_marker_exists(self):
        self.enqueue("import sys\nfrom pathlib import Path\n"
                     "assert sys.argv[-1]!='resume'\n"
                     "if not Path('interrupted').exists():\n Path('interrupted').touch()\n raise SystemExit(75)",
                     resume=["resume"], extra={"resume_if_exists":"run-signature.json"})
        self.assertEqual(self.start().wait(timeout=8), 75)
        self.assertEqual(self.start().wait(timeout=8), 0)
        self.assertEqual(self.result()["attempt"], 2)
        self.assertNotIn("resume", self.result()["argv"])

    def test_unowned_legacy_task_preserves_other_work(self):
        self.enqueue("pass", name="legacy")
        (self.queue / "legacy.ready.json").rename(self.queue / "legacy.active.json")
        self.enqueue("pass", name="valid")
        self.assertEqual(self.start().wait(timeout=8), 0)
        self.assertTrue((self.queue / "legacy.active.json").is_file())
        self.assertTrue((self.queue / "legacy.legacy-owner-unknown.json").is_file())
        self.assertEqual(self.result("valid")["state"], "complete")

    def test_grandchild_holds_lease_after_worker_and_wrapper_exit(self):
        trainer = self.root / "trainer.py"
        trainer.write_text("from pathlib import Path\nimport time\n"
                           "Path('grandchild_ready').touch()\ntime.sleep(.8)\nPath('grandchild_done').touch()")
        self.enqueue("from pathlib import Path\nimport os,sys,subprocess\n"
                              "if sys.argv[-1]=='resume':\n assert Path('grandchild_done').exists()\n"
                              "else:\n Path('wrapper.pid').write_text(str(os.getpid()))\n"
                              " fd=int(os.environ['HPML_WORK_LEASE_FD'])\n"
                              " subprocess.run([sys.executable,'trainer.py'],check=True,pass_fds=(fd,))",
                              resume=["resume"])
        ready = self.queue / "probe.ready.json"
        req = json.loads(ready.read_text())
        req["source_hashes"][str(trainer)] = hashlib.sha256(trainer.read_bytes()).hexdigest()
        req["child_argvs"] = [[sys.executable, str(trainer)]]
        ready.write_text(json.dumps(req))
        owner = self.start()
        self.wait_for("grandchild_ready")
        owner.kill()
        owner.wait(timeout=8)
        os.kill(int((self.root / "wrapper.pid").read_text()), signal.SIGKILL)
        self.assertEqual(self.start("early").wait(timeout=8), 0)
        self.assertEqual(len(list((self.queue / "probe.attempts").glob("*.json"))), 1)
        self.wait_for("grandchild_done")
        time.sleep(.08)
        self.assertEqual(self.start("replacement").wait(timeout=8), 0)
        self.assertEqual(self.result()["attempt"], 2)

    def test_worker_loss_preserves_live_child_lease(self):
        self.enqueue("import sys,time\nfrom pathlib import Path\n"
                     "if sys.argv[-1]=='resume':\n assert Path('child_done').exists()\n"
                     "else:\n Path('started').touch()\n time.sleep(.6)\n Path('child_done').touch()", resume=["resume"])
        owner = self.start()
        self.wait_for("started")
        owner.kill()
        owner.wait(timeout=8)
        self.assertEqual(self.start("early").wait(timeout=8), 0)
        self.assertEqual(len(list((self.queue / "probe.attempts").glob("*.json"))), 1)
        self.wait_for("child_done")
        time.sleep(.08)
        self.assertEqual(self.start("replacement").wait(timeout=8), 0)
        receipts = [json.loads(p.read_text()) for p in sorted((self.queue / "probe.attempts").glob("*.json"))]
        self.assertEqual([r["state"] for r in receipts], ["interrupted", "complete"])


if __name__ == "__main__":
    unittest.main()
