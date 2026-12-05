import json
from pathlib import Path
import tempfile
import unittest

from training.study_comparison import aggregate, rows, TARGET


def rates(tokens, seconds):
    return dict(requests=64,committed_tokens=tokens,request_seconds=seconds,
                tokens_per_request_second=tokens/seconds,gpu_seconds_per_1000_tokens=1000*seconds/tokens)


class ComparisonTests(unittest.TestCase):
    def test_equal_units_and_weighted_round_average_across_schemas(self):
        native = dict(totals=dict(qwen=rates(120,10),draft=dict(rates(120,5),accepted_tokens=30,
                                                                 accepted_before_cap=32,verification_rounds=20)),
                      greedy_mismatches=[],greedy_pairs=64,request_throughput_ratio_draft_over_qwen=2)
        reserve = dict(totals={"greedy":{"qwen":rates(120,10),"reserve":rates(120,5)}},
                       round_totals_by_mode={"greedy":{"1":{"accepted":10,"verifications":5},
                                                       "2":{"accepted":20,"verifications":15}}},
                       greedy_mismatches=[],greedy_pairs=64,request_throughput_ratio_reserve_over_qwen={"greedy":2})
        a = aggregate(native,"eagle3","greedy")
        self.assertEqual(a,aggregate(reserve,"experiment2","greedy"))
        self.assertEqual(a["accepted_draft_tokens_per_verification"],1.5)
        self.assertEqual(a["draft_mean_request_s"],5/64)
        self.assertEqual(a["speedup"],2)
        native["totals"]["draft"]["tokens_per_request_second"]=50
        with self.assertRaisesRegex(ValueError,"units"):
            aggregate(native,"eagle3","greedy")

    def test_stochastic_keeps_distinct_output_counts_and_has_no_parity_claim(self):
        data=dict(totals=dict(qwen=rates(128,4),draft=dict(rates(64,1),accepted_tokens=0,verification_rounds=0)),
                  greedy_pairs=0,greedy_mismatches=[],request_throughput_ratio_draft_over_qwen=2)
        record=aggregate(data,"dflash","stochastic")
        self.assertIsNone(record["accepted_draft_tokens_per_verification"])
        self.assertEqual(record["greedy_parity"],"independent samples")

    def test_pending_rows_have_no_fabricated_measurements(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"data").mkdir()
            (root/"data/local-round1-training-inputs.json").write_text(json.dumps(dict(status="passed",target_revision=TARGET,
                rung="local-round1",training_eligibility={"eligible_turns":18618})))
            (root/"teacher-snapshot.json").write_text("{}")
            registry=root/"study-local-round1/experiment2-s42/study-candidates.json"
            registry.parent.mkdir(parents=True)
            registry.write_text('{"completed_steps":69}')
            result=list(rows(root))
            self.assertEqual(len(result),10)
            self.assertEqual({r["planned_updates"] for r in result},{72})
            self.assertEqual({r["durable_updates"] for r in result if r["method"]=="experiment2"},{69})
            self.assertTrue(all("speedup" not in r and r["measurement"]=="pending" for r in result))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class PublicationTests(unittest.TestCase):
    def test_native_and_experiment2_queue_states_follow_declared_outputs(self):
        from training.study_comparison import queue_states
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root/"data/local-round1-training-inputs.json",
                 dict(status="passed",target_revision=TARGET,rung="local-round1",training_eligibility={"eligible_turns":18618}))
            save(root/"teacher-snapshot.json",{})
            for method in ("eagle3", "experiment2"):
                stem = "local-round1-native-eagle3-greedy-519435e7" if method=="eagle3" else "local-round1-responses-greedy-519435e7"
                artifact = f"study-local-round1/{method}-s42/responses/greedy/complete.json"
                for state in ("failed","blocked","interrupted","complete"):
                    with self.subTest(method=method, state=state):
                        suffix = "active" if state=="interrupted" else "finished"
                        desc = root/"queue"/f"{stem}.{suffix}.json"
                        save(desc, {"produces":[{"path":artifact}]})
                        save(root/"queue"/(stem+".result.json"),{"state":state})
                        if suffix=="active":
                            save(root/"queue"/(stem+".attempts/0001.json"),{"state":state})
                        self.assertEqual(queue_states(root)[artifact],state)
                        if state=="complete":
                            with self.assertRaisesRegex(ValueError,"missing publication"):
                                list(rows(root))
                        desc.unlink()

    def test_both_published_schemas_validate_and_bind_their_producers(self):
        from training.study_comparison import measurement, PANEL_SHA, sha_file
        with tempfile.TemporaryDirectory() as tmp:
            for method in ("eagle3","experiment2"):
                run = Path(tmp)/method
                folder = run/"responses/greedy"
                prod, release, weights, snapshot = "a"*40, "b"*40, "c"*64, "d"*64
                uuid = "12345678-1234-4321-a234-123456789abc"
                done = dict(status="passed",source_commit=prod,optimizer={"checkpoint_step":72},
                            arm=method if method=="eagle3" else "b-a8",teacher_revision=TARGET,
                            checkpoint_sha256=weights,sha256=weights)
                save(run/"training-complete.json",done)
                header=dict(target_revision=TARGET,panel_sha256=PANEL_SHA)
                identity=dict(header,producer_commit=prod,source_commit=release,law="greedy")
                config=dict(header,gpu_uuid=uuid,gpu_model="NVIDIA H100 80GB HBM3",gpu_count=1,batch_size=1,repeats=2)
                summary=dict(greedy_mismatches=[],greedy_pairs=64)
                save(folder/"responses.jsonl",{})
                if method=="experiment2":
                    config.update(target_snapshot_sha256=snapshot,update=72,checkpoint_sha256=weights,
                                  panel_size=32,max_new_tokens=2048,decode=["greedy"],temperature=1.,training_purpose="study")
                    identity.update(arm="b-a8",producer_receipt_sha256=sha_file(run/"training-complete.json"),
                                    snapshot_sha256=snapshot,step=72)
                    save(folder/"conditional-drift.json",{})
                    complete=dict(identity=identity,checkpoint_sha256=weights)
                    summary.update(totals={"greedy":{"qwen":rates(640,32),"reserve":rates(640,16)}},
                                   request_throughput_ratio_reserve_over_qwen={"greedy":2.},
                                   round_totals_by_mode={"greedy":{"1":{"accepted":10,"verifications":20}}})
                else:
                    exported=run/"export/hpml_export.json"
                    save(exported,dict(status="passed",method=method,producer_commit=prod,target_revision=TARGET,
                                       training_receipt_sha256=sha_file(run/"training-complete.json"),
                                       snapshot_sha256=snapshot,candidate_sha256=weights))
                    identity.update(method=method,candidate_sha256=weights,export_receipt_sha256=sha_file(exported))
                    config.update(identity,cap=2048,rows=32,warmup=2,target_temperature=1.,sampling_temperature=0.,
                                  snapshot_sha256=snapshot,backend="DeepSpec eager SDPA")
                    complete=dict(method=method,law="greedy",export_receipt_sha256=sha_file(exported))
                    summary.update(totals=dict(qwen=rates(640,32),draft=dict(rates(640,16),accepted_tokens=10,verification_rounds=20)),
                                   requests_per_arm=64,request_throughput_ratio_draft_over_qwen=2.)
                save(folder/"run.json",config)
                save(folder/"summary.json",summary)
                files={p.name:sha_file(p) for p in folder.iterdir()}
                save(folder/"complete.json",dict(complete,files=files,status="passed",gpu_uuid=uuid))
                if method=="eagle3":
                    save(folder/"publication.json",dict(status="passed",identity=identity,completion_sha256=sha_file(folder/"complete.json")))
                result=measurement(run,method,"greedy",done,snapshot)
                self.assertEqual(result["speedup"],2.)
                self.assertEqual(result["checkpoint_sha256"],weights)
                save(folder/"summary.json",dict(summary,greedy_pairs=1))
                with self.assertRaisesRegex(ValueError,"changed|Changed"):
                    measurement(run,method,"greedy",done,snapshot)
