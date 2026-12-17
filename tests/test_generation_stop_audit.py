import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from training import audit_generation as audit
from training import regenerate_turns as gen


class StopAuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.directory = root / "generation"
        self.directory.mkdir()
        model = root / audit.REVISION
        model.mkdir()
        self.stops = [151645, 151643]
        assets = {"config.json": {"eos_token_id": self.stops[0]},
                  "generation_config.json": {"eos_token_id": self.stops},
                  "tokenizer_config.json": {"eos_token": "<end>", "added_tokens_decoder": {
                      "151645": {"content": "<end>"}, "151643": {"content": "<extra-end>"}}},
                  "tokenizer.json": {}}
        for name, value in assets.items():
            (model / name).write_text(json.dumps(value))
        hashes = {name: audit.sha_file(model / name) for name in assets}
        self.snapshot = root / "teacher-snapshot.json"
        self.snapshot.write_text(json.dumps(dict(path=str(model), revision=audit.REVISION,
                                                model_id="Qwen/Qwen3-8B", verified_sha256=hashes)))
        self.ident = dict(model_id="Qwen/Qwen3-8B", revision=audit.REVISION, policy=gen.POLICY,
                          script_sha256=audit.GENERATOR_SHA256, runtime={"vllm": "0.25.1"},
                          split="train", stop_token_ids=self.stops,
                          tokenizer_files={k:v for k,v in hashes.items() if k != "config.json"})
        (self.directory / "skips.jsonl").write_bytes(b"")

    def row(self, pos, answer, finish, stop, *, prefix=8, ordinal=0):
        cid = f"chat-{ordinal}"
        cap = min(4096, 8192-prefix)
        return dict(id=f"{cid}/assistant/{pos}", conversation_id=cid, group_id=cid,
                    source="fixture", split="train", conversation_index=ordinal, turn_index=pos,
                    prompt_ids=[102] * prefix, completion_ids=answer,
                    assistant_loss_mask=[0] * prefix + [1] * len(answer), finish_reason=finish, stop_reason=stop,
                    tokenizer_revision=audit.REVISION, target_revision=audit.REVISION, seed=gen.seed_for(cid,pos),
                    generation_config={**gen.POLICY, "max_tokens": cap, "stop_token_ids": self.stops})

    def register(self, rows):
        (self.directory / "turns.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
        self.manifest = dict(identity=self.ident, counts={"generated":len(rows),"skipped":0},
                             files={f:audit.sha_file(self.directory/f) for f in ("turns.jsonl","skips.jsonl")})
        (self.directory/"manifest.json").write_text(json.dumps(self.manifest))

    def test_primary_and_added_stop_ids_and_capped_history(self):
        rows = [self.row(1,[7]*4096,"length",None), self.row(3,[151645],"stop",None),
                self.row(1,[151643],"stop",151643,prefix=8191,ordinal=1),
                self.row(3,[8,9],"length",None,prefix=8190,ordinal=1)]
        self.register(rows)
        receipt = audit.publish(self.directory, self.snapshot)
        info = json.loads(receipt.read_bytes())
        self.assertEqual(info["generation_manifest_sha256"], audit.sha_file(self.directory/"manifest.json"))
        self.assertEqual(info["output_counts"], dict(length=2,stop=2,one_token=2,completion_tokens=4100,
                                                      generated_after_prior_length_cap=1))
        data = receipt.read_bytes()
        self.assertEqual(audit.publish(self.directory,self.snapshot).read_bytes(), data)

    def test_rejects_corrupt_resigned_outputs_and_revokes_old_pass(self):
        good = self.row(1,[151645],"stop",None)
        self.register([good])
        receipt = audit.publish(self.directory, self.snapshot)
        for row in (self.row(1,[7],"stop",None), self.row(1,[151643],"stop",None),
                    self.row(1,[151645,17,151643],"stop",151643), self.row(1,[7],"length",None),
                    self.row(1,[7,151645],"length",None,prefix=8190),
                    self.row(1,[151643],"stop",151645), {**good, "seed": -1}):
            self.register([row])
            with self.assertRaises(ValueError):
                audit.publish(self.directory,self.snapshot)
            self.assertFalse(receipt.exists())

    def test_screening_bridge_audits_inherited_exports_before_running_frozen_screen(self):
        from training import screen_after_generation_audit as bridge
        self.register([self.row(1,[151645],"stop",None)])
        prior = self.directory.parent / "previous"
        prior.mkdir()
        previous_export = self.directory.parent / "earlier-export"
        previous_export.mkdir()
        for file in ("turns.jsonl", "skips.jsonl", "manifest.json"):
            (previous_export/file).write_bytes((self.directory/file).read_bytes())
        (prior/"manifest.json").write_text(json.dumps({"generation_exports": [{"directory": str(previous_export)}]}))
        argv = ["screen", "--snapshot", str(self.snapshot), "--generation", str(self.directory),
                "--previous", str(prior), "--rung", "100k"]
        with patch("sys.argv", argv), patch.object(bridge.screen_generated, "main") as screen:
            bridge.main()
            screen.assert_called_once()
            (previous_export/"skips.jsonl").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                bridge.main()
            screen.assert_called_once()
        self.assertTrue((self.directory.parent/"generation-generation-audit.json").is_file())
        self.assertFalse((self.directory.parent/"earlier-export-generation-audit.json").exists())

    def test_immutable_hash_and_sealed_split(self):
        self.register([self.row(1,[151645],"stop",None)])
        (self.directory/"skips.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "checksum"):
            audit.publish(self.directory,self.snapshot)
        self.ident["split"]="test"
        self.register([])
        with self.assertRaisesRegex(ValueError, "pre-final"):
            audit.publish(self.directory,self.snapshot)


if __name__ == "__main__":
    unittest.main()
