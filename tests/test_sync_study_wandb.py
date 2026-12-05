import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from training import sync_wandb as sync


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def row(step, wall, kl=None):
    r = dict(step=step, phase="warmup", training_work={"assistant_input_tokens":22,"secret":"private"},
             gpu_training_timing=[{"training_step_wall_seconds":wall,"node":"private"}],
             traces=[{"content":"private"}])
    if kl is not None:
        r.update(kl=kl)
    return r


class ProgressTest(unittest.TestCase):
    def test_replayed_attempt_uses_current_step_and_durable_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = root/"data/local-round1-training-inputs.json"
            put(inputs, {"status":"passed","rung":"local-round1","target_revision":"rev",
                         "training_eligibility":{"eligible_turns":128},"selection_turns":10})
            run = root/"study-local-round1/experiment2-s42"
            run.mkdir(parents=True)
            put(run/"study-candidates.json",{"completed_steps":1})
            updates = [row(1,3),row(2,4),row(3,4),row(2,5)]
            (run/"optimizer-work.jsonl").write_text("".join(json.dumps(r)+"\n" for r in updates)+'{"step"')
            (run/"metrics.jsonl").write_text("".join(json.dumps(r)+"\n" for r in [row(1,3,2.1),row(2,5,2.)]))
            run_id, _, history, summary = sync.snapshot(root,"experiment2")
            self.assertEqual(run_id,sync.EXP2_ID)
            self.assertEqual(set(history),{1})
            self.assertEqual(summary["progress/observed_updates"],2)
            self.assertEqual(summary["observed/compute/update_seconds"],5)
            self.assertNotIn("private",json.dumps([history,summary]))
            put(run/"study-candidates.json",{"completed_steps":2})
            self.assertEqual(sync.snapshot(root,"experiment2")[2][2]["train/kl"],2.)
            self.assertNotIn(3,sync.snapshot(root,"experiment2")[2])
            # A newer audit row has finished its optimizer step, while KL/validation has yet to publish.
            (run/"optimizer-work.jsonl").write_text("".join(json.dumps(r)+"\n" for r in updates+[row(3,6)]))
            self.assertEqual(sync.snapshot(root,"experiment2")[3]["progress/observed_updates"],2)

    def test_legacy_history_is_preserved_and_noop_skips_write(self):
        history = {1:{"train/update":1,"train/kl":2.},2:{"train/update":2,"train/kl":1.}}
        config = {"sync_inputs_sha256":"abc"}
        summary = {"progress/training_status":"running","progress/durable_updates":2,"inference/status":"pending"}
        remote = SimpleNamespace(config={"inputs_sha256":"abc",**config},
                                 summary={**summary,"progress/history_points":2})
        wandb = SimpleNamespace(init=lambda **kwargs: self.fail("unnecessary upload"))
        with patch.object(sync,"snapshot",return_value=("id",config,history,summary)), \
             patch.object(sync,"remote_state",return_value=(remote,{1:{"train/update":1},2:history[2]})):
            result = sync.sync_run(wandb,Path("."),"experiment2","test")
        self.assertEqual(result["history_points"],2)

    def test_delayed_readback_appends_each_update_once(self):
        config = {"sync_inputs_sha256":"abc"}
        history = {1:{"train/update":1,"train/kl":2.}}
        summary = {"progress/training_status":"running","progress/durable_updates":1,"inference/status":"pending"}
        confirmed = SimpleNamespace(config=config,summary={**summary,"progress/history_points":1})
        wandb = MagicMock()
        active = wandb.init.return_value.__enter__.return_value
        reads = [(None,{}), (None,{}), (confirmed,{1:history[1]})]
        with patch.object(sync, "snapshot", return_value=("id",config,history,summary)), \
             patch.object(sync,"upload_settings"), patch.object(sync.time,"sleep") as sleep, \
             patch.object(sync,"remote_state",side_effect=reads) as server:
            result = sync.sync_run(wandb,Path("."),"experiment2","test")
        self.assertEqual(result["history_points"],1)
        self.assertEqual(server.call_count,3)
        sleep.assert_called_once_with(2)
        wandb.init.assert_called_once()
        active.log.assert_called_once_with(history[1])

    def test_server_summary_and_reserve_only_elapsed_fallback(self):
        remote = SimpleNamespace(_attrs={"summaryMetrics":'{"progress/durable_updates":5}'}, summary={})
        self.assertEqual(sync.server_summary(remote)["progress/durable_updates"],5)
        self.assertEqual(sync.metrics({"step":1,"phase":"joint","elapsed_seconds":4.})["compute/update_seconds"],4.)
        self.assertNotIn("compute/update_seconds",sync.metrics({"step":1,"native_loss":1.,"elapsed_seconds":44.}))

    def test_remote_prefix_cannot_gain_duplicates_or_overwrite_different_losses(self):
        hist = {1:{"train/update":1,"train/kl":2.},2:{"train/update":2,"train/kl":1.}}
        cfg = {"sync_inputs_sha256":"abc"}
        summary = {"progress/training_status":"running","progress/durable_updates":2}
        remote = SimpleNamespace(config=cfg,summary={})
        for prior, text in [({2:hist[2]}, "missing"), ({1:{"train/update":1,"train/kl":300.}}, "scalars differ")]:
            with self.subTest(text=text), patch.object(sync, "snapshot", return_value=("id",cfg,hist,summary)), \
                 patch.object(sync, "remote_state", return_value=(remote,prior)):
                with self.assertRaisesRegex(ValueError, text):
                    sync.sync_run(None,Path("."),"experiment2","test")

    def test_export_aggregate_scalars_only_and_verify_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            folder = run/"responses/greedy"
            raw = {"totals":{"qwen":{"tokens_per_request_second":10},"draft":{"tokens_per_request_second":20}},
                   "request_throughput_ratio_draft_over_qwen":2.,"greedy_mismatches":[{"id":"private"}]}
            put(folder/"summary.json",raw)
            put(folder/"complete.json",{"status":"passed","method":"eagle3","law":"greedy",
                                      "files":{"summary.json":sync.digest(folder/"summary.json")}})
            result = sync.benchmarks(run,"eagle3")
            self.assertEqual(result["inference/greedy/speedup_vs_qwen"],2.)
            self.assertNotIn("private",json.dumps(result))
            put(folder/"summary.json",{})
            with self.assertRaisesRegex(ValueError,"digest"):
                sync.benchmarks(run,"eagle3")
