import unittest
from pathlib import Path

from training.reuse.peers import catalog, verify


class Peers(unittest.TestCase):
    def test_registered_models(self):
        c = catalog()
        self.assertEqual(set(c["models"]), {"dspine", "xpress"})
        for name, m in c["models"].items():
            self.assertEqual(m["target"], "Qwen/Qwen3-8B")
            self.assertRegex(m["revision"], "^[a-f0-9]{40}$")
            self.assertRegex(c["sources"][name]["revision"], "^[a-f0-9]{40}$")
            self.assertEqual(set(m["files"]), {"config.json", "model.safetensors"})
            for item in m["files"].values():
                self.assertRegex(item["sha256"], "^[a-f0-9]{64}$")
                self.assertGreater(item["size"], 1000)
            with self.assertRaises(ValueError):
                verify(name, Path("unverified"))
