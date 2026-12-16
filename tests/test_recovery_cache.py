"""Enforce disjoint training and validation caches and original Qwen checksums."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from training.reuse.recovery_cache import build, item, main, stage


class TestRecoveryCache(TestCase):
    def test_nested_private_destination(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            dest = root/"source-revision"/"job"
            refs = []
            for i in (0,512):
                raw = str(i).encode()
                path = root/item(i)
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(raw)
                refs.append(({i:({"sha":sha256(raw).hexdigest()},None)},{}))
            with patch("sys.argv",["pack",str(root),str(dest),str(root)]), \
                    patch("training.reuse.recovery_cache.roster",side_effect=refs):
                main()
                with self.assertRaises(FileExistsError):
                    main()
            self.assertEqual(sorted(x.name for x in dest.iterdir()),["train.zip","validation.zip"])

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
