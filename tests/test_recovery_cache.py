"""Enforce disjoint training and validation caches and original Qwen checksums."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from training.reuse.recovery_cache import build, item, stage


class TestRecoveryCache(TestCase):
    def test_original_bytes_only(self):
        with TemporaryDirectory() as temp:
            p = Path(temp)
            path = p/"train.zip"
            refs = {}
            for i in (0,3,512):
                raw = str(i).encode()
                dest = p/item(i)
                dest.parent.mkdir(exist_ok=True)
                dest.write_bytes(raw)
                refs[i] = ({"sha":sha256(raw).hexdigest()},None)
            subset = {i:refs[i] for i in (0,3)}
            build(p,subset,path)
            fresh = stage(path,subset,p/"fresh")
            for i in subset:
                self.assertEqual((p/item(i)).read_bytes(),(fresh/item(i)).read_bytes())
            self.assertFalse((fresh/item(512)).exists())
            with self.assertRaises(ValueError):
                stage(path,refs,p/"wrong")
            with self.assertRaises(FileExistsError):
                build(p,subset,path)
            subset[0] = refs[512]
            with self.assertRaises(ValueError):
                stage(path,subset,p/"swap")
            with self.assertRaises(ValueError):
                build(p,subset,p/"swap.zip")
