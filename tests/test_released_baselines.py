import copy
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from training.acquire_released import checked_source, load_catalog, verify_file, verify_release
from training.qualify_released import PROMPTS, check_rows, main as qualify


class ReleasedBaselines(unittest.TestCase):
    def test_catalog_integrity(self):
        catalog = load_catalog()
        self.assertEqual(set(catalog["models"]), {"eagle3","peagle","dflash-author","dflash-deepspec","dspark"})
        for release in catalog["models"].values():
            self.assertRegex(release["revision"], r"^[0-9a-f]{40}$")
            self.assertIn(release["source"], catalog["sources"])
            self.assertRegex(release["files"]["model.safetensors"]["sha256"], r"^[0-9a-f]{64}$")
            for name, spec in release["files"].items():
                self.assertGreater(spec["size"], 0)
                self.assertEqual(Path(name).name, name)
                self.assertTrue("sha256" in spec or "git_blob_sha1" in spec)

    def test_same_size_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weight"
            path.write_bytes(b"abc")
            for method, digest in [("sha256", hashlib.sha256(b"abd").hexdigest()),
                                   ("git_blob_sha1", hashlib.sha1(b"blob 3\x00abd").hexdigest())]:
                with self.subTest(method=method), self.assertRaisesRegex(ValueError, "checksum"):
                    verify_file(path, {"size": 3, method: digest})
            with self.assertRaisesRegex(ValueError, "wrong-sized"):
                verify_file(path, {"size": 4,"sha256":"0"*64})
            with self.assertRaisesRegex(ValueError, "Missing checksum"):
                verify_file(path, {"size":3})

    def test_model_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp) / "revision"
            snapshot.mkdir()
            config = {"architectures":["Qwen3DSparkModel"], "block_size":7, "num_hidden_layers":5,
                      "markov_rank":256, "enable_confidence_head":True, "target_layer_ids":[1,9,17,25,33],
                      "hidden_size":4096, "vocab_size":151936}
            for good in (True, False):
                config["enable_confidence_head"] = good
                data = json.dumps(config).encode()
                (snapshot/"config.json").write_bytes(data)
                spec = {"revision":snapshot.name, "id":"fixture", "architecture":"Qwen3DSparkModel",
                        "files":{"config.json":{"size":len(data),"sha256":hashlib.sha256(data).hexdigest()}}}
                with self.assertRaisesRegex(ValueError, "monolithic"):
                    verify_release("dspark", snapshot, spec)
                (snapshot/"model.safetensors").write_bytes(b"weight")
                spec["files"]["model.safetensors"] = {"size":6,"sha256":hashlib.sha256(b"weight").hexdigest()}
                if good:
                    self.assertEqual(verify_release("dspark", snapshot, spec)["status"], "verified")
                else:
                    with self.assertRaisesRegex(ValueError, "geometry"):
                        verify_release("dspark", snapshot, spec)
            # A correctly hashed but incomplete weight inventory must fail.
            name = "model.safetensors.index.json"
            index = json.dumps({"weight_map":{"x":"omitted.safetensors"}}).encode()
            (snapshot/name).write_bytes(index)
            spec["files"][name] = {"size":len(index),"sha256":hashlib.sha256(index).hexdigest()}
            with self.assertRaisesRegex(ValueError, "registered weight shards"):
                verify_release("dspark", snapshot, spec)

    def test_recheck_clears_stale_pass_with_missing_or_malformed_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"dspark"
            folder.mkdir()
            passed = folder/"comparison.json"
            for corrupt in (False, True):
                passed.write_text("{}")
                if corrupt:
                    (folder/"ar.json").write_text("bad")
                with patch("sys.argv", ["p","compare","--method","dspark","--root",tmp,"--output",tmp]):
                    with self.assertRaises((ValueError,FileNotFoundError)):
                        qualify()
                self.assertFalse(passed.exists())

    def test_source_checkout_preserves_build_outputs_and_detects_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            git = ["git","-C",tmp]
            subprocess.run(git + ["init","-q"], check=True)
            (root/"module.py").write_text("pass")
            subprocess.run(git + ["add","module.py"], check=True)
            subprocess.run(git + ["-c","user.name=test","-c","user.email=test@local",
                                   "commit","-qm","fixture"], check=True)
            pin = {"revision":subprocess.check_output(git + ["rev-parse","HEAD"], text=True).strip()}
            (root/"package.egg-info").mkdir()
            (root/"package.egg-info"/"PKG-INFO").touch()
            checked_source(root, pin)
            with self.assertRaises(ValueError):
                checked_source(root, {"revision":"0"*40})
            (root/"shadow.py").touch()
            with self.assertRaises(ValueError):
                checked_source(root, pin)
            (root/"shadow.py").unlink()
            (root/"module.py").write_text("changed")
            with self.assertRaises(ValueError):
                checked_source(root, pin)

    def test_matches_require_complete_greedy_evidence(self):
        rows = [{"prompt":p, "prompt_ids":[1], "completion_ids":[2,3]} for p in PROMPTS]
        ar = {"stage":"ar", "identity":{"fixture":1}, "outputs":rows}
        draft = {**copy.deepcopy(ar), "stage":"draft", "evidence":{"seven_observed":True}}
        check_rows(ar,draft)
        for field in ("identity","missing","prompt_ids","completion_ids","seven"):
            record = copy.deepcopy(draft)
            if field == "identity":
                record["identity"] = {}
            elif field == "missing":
                record["outputs"].pop()
            elif field == "seven":
                record["evidence"]["seven_observed"] = False
            else:
                record["outputs"][0][field].append(4)
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_rows(ar,record)

if __name__ == "__main__":
    unittest.main()
