import json
from pathlib import Path
import tempfile
import unittest
from training.compare_reserve_pilot import collect_cycles, estimate, digest


class PilotComparisonTests(unittest.TestCase):
    def test_resampling_pairs_groups_and_uses_summed_duration(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cycles.jsonl"
            records = []
            for arm, accept, multiplier in (("base", 1, 1), ("multi", 2, 2)):
                for idx, group, source in ((0, "a", "s"), (1, "a", "s"), (2, "b", "t")):
                    records.append({"candidate": arm, "mode": "greedy", "id": str(idx), "cut":idx,
                                    "seed":idx, "repeat":0, "group_id":group, "source":source,
                                    "accepted":[accept], "work":{"emitted_tokens": (idx + 1) * multiplier},
                                    "cycle_seconds":float(idx + 1)})
            p.write_text("".join(json.dumps(r) + "\n" for r in records))
            run = {k: "fixture" for k in ("selection_sha256", "teacher_revision", "comparison", "timing", "torch",
                                           "gpu_model", "cuda_runtime", "transformers", "evaluation_source_sha256")}
            run.update(mode="greedy", seed=42, requested_turns=3, repetitions=1, warmup_turns_per_candidate_repeat=1,
                       checkpoint_sha256={"base":"base-hash", "multi":"multi-hash"})
            run_path = Path(d) / "run.json"
            run_path.write_text(json.dumps(run))
            summary = {"run_sha256":digest(run_path), "cycles_sha256":digest(p), "protocol": {},
                       "curricula": {"base": {}, "multi": {}}, "candidates":{"base":{"cycles":3}, "multi":{"cycles":3}}}
            summary_path = Path(d) / "summary.json"
            summary_path.write_text(json.dumps(summary))
            result = estimate(collect_cycles([p], ["base", "multi"]), 50, 42)
            self.assertEqual(result["groups"], 2)
            self.assertEqual(result["paired_cycles"], 3)
            self.assertEqual(result["first_round_accepted_difference"]["ci95"], [1., 1.])
            self.assertEqual(result["committed_throughput_relative_difference"]["ci95"], [1., 1.])
            for r in records:
                r["accepted"] = [1,1] if r["candidate"] == "base" else [1,3,2,1]
            p.write_text("".join(json.dumps(r)+"\n" for r in records))
            summary["cycles_sha256"] = digest(p)
            summary_path.write_text(json.dumps(summary))
            phases = estimate(collect_cycles([p],["base","multi"]),50,42)
            self.assertEqual(phases["first_round_accepted_difference"]["point"],0)
            self.assertEqual(phases["r1_accepted_per_original_cycle_difference"]["ci95"],[2.,2.])
            self.assertEqual(phases["r2_accepted_per_original_cycle_difference"]["ci95"],[2.,2.])
            self.assertEqual(phases["r3_accepted_per_original_cycle_difference"]["ci95"],[1.,1.])
            self.assertEqual(phases["whole_cycle_accepted_per_original_cycle_difference"]["ci95"],[5.,5.])
            self.assertEqual(phases["accepted_per_verification_round_difference"]["ci95"],[.75,.75])
            p.write_text("".join(json.dumps(r) + "\n" for r in records[:-1]))
            with self.assertRaisesRegex(ValueError, "differ"):
                collect_cycles([p], ["base", "multi"])
            summary["cycles_sha256"] = digest(p)
            summary_path.write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, "lacks expected"):
                collect_cycles([p], ["base", "multi"])
