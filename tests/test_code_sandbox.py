"""Use synthetic programs to qualify the WebAssembly interpreter and outcome labels."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from training.reuse.code_sandbox import isolated, prepare, program


class SandboxTests(unittest.TestCase):
    def test_bad_archive_and_invalid_input(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"bad.zip"
            path.write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                prepare(path, Path(tmp)/"guest")
        with self.assertRaises(ValueError):
            program("test", "checks", "bad name", "marker")

    @unittest.skipUnless(os.environ.get("HPML_WASI_ZIP"), "Run the integration test with the pinned WASI zip")
    def test_qualified_guest(self):
        checks = "def check(candidate): assert candidate(3) == 6"
        with isolated(Path(os.environ["HPML_WASI_ZIP"])) as run:
            for source, result in [
                ("def f(x): return x*2", "pass"),
                ("def f(x): return x*3", "fail"),
                ("def f(x):", "syntax"),
                ("def f(x): raise RuntimeError()", "runtime"),
                ("def f(x): raise SystemExit(0)", "runtime"),
                ("def f(x):\n while True: pass", "fuel"),
                ("import os\ndef f(x): return x*2 if set(os.listdir('/'))=={'lib'} else 0", "pass"),
                ("def f(x):\n open('/write-test','w')\n return 6", "runtime"),
                ("from typing import List\ndef f(x: int): return sum([x,x])", "pass"),
            ]:
                self.assertEqual(run(source, checks, "f"), result)
