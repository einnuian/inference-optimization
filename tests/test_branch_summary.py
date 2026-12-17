"""Check the registered contrast against direct paired resampling and corrupted receipts."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from training.candidate_retention import sha_file, write_json
from training.reuse import branch_summary as b
from training.reuse.paired import export


def sample():
    rows = []
    for i in range(1, 5):
        for protocol in b.PROTOCOLS:
            for m, s in b.MODELS.values():
                rank = 9
                if m == "compact-read":
                    rank = 8 if i > s-42 else 0
                if m == "compact-dense" and i == 1:
                    rank = 1
                n = 6 if i == 3 and protocol == "streamed" else 7
                r = dict(window=i, protocol=protocol, model=m, seed=s, same_reference=int(i != 3),
                         common=4 if i == 3 else n, length=n, base=0, chain=int(rank == 1), first_rank=rank)
                for w in b.SIZES:
                    r[f"roots{w}"] = 8
                    r[f"tree{w}"] = int(0 < rank <= 8)
                    for k in b.FIRST:
                        r[f"tree{w}_first{k}"] = int(0 < rank <= k)
                rows.append(r)
    return rows


class BranchSummaryTest(TestCase):
    def test_paired_distribution_and_shorter_reference(self):
        summary = b.summarize(sample(), groups=4, trials=501)
        primary, = [r for r in summary["effects"] if r["primary"]]
        self.assertEqual([primary[k] for k in ("protocol", "model", "reference", "metric")],
                         ["recorded_causal", "compact-read", "compact-dense", "first8"])
        delta = np.array([-2/3, 2/3, 1, 1])
        direct = np.random.default_rng(20261213).choice(delta, (501, 4)).mean(axis=1)
        self.assertAlmostEqual(primary["difference"], delta.mean())
        np.testing.assert_allclose([primary["low"], primary["high"]], np.quantile(direct, [.025, .975]))
        self.assertEqual([primary["worse"], primary["improved"]], [1, 3])
        self.assertEqual(len(summary["effects"]), 48)
        self.assertEqual(len(summary["seeds"]), 24)
        self.assertEqual([r["first8"] for r in summary["seeds"] if r["model"] == "compact-read"],
                         [4, 3, 2]*2)
        self.assertEqual([r["positions"] for r in summary["references"]], [28, 27])
        self.assertEqual({r["identical"] for r in summary["references"]}, {3})
        self.assertEqual({r["same_first"] for r in summary["references"]}, {4})

    def test_reject_protocol_seed_and_path_errors(self):
        rows = sample()
        for broken in [rows[:-1], rows+[rows[-1]], rows[::-1]]:
            with self.assertRaises(ValueError):
                b.checked(broken, 4)
        for patch_row in [dict(window=2), dict(seed=41), dict(protocol="other"), dict(length=6),
                          dict(same_reference=0), dict(common=6), dict(tree31_first2=1),
                          dict(roots31=4), dict(chain=1), dict(base=8), dict(first_rank=17)]:
            with self.assertRaises(ValueError):
                b.checked([dict(rows[0], **patch_row)]+rows[1:], 4)

    def test_files_pinned_to_registration_and_results(self):
        with TemporaryDirectory() as d:
            path = Path(d)
            rows = sample()
            data = path/"matches.csv"
            data.write_text(export(rows))
            write_json(path/"panel.json", dict(release=b.LOCK_RELEASE, register=b.REGISTER, members="x"))
            checksum = sha_file(path/"panel.json")
            note = dict(release=b.RELEASE, register=b.REGISTER, weights=b.WEIGHTS,
                        matches=sha_file(data), lock=checksum, platform=dict(threads=16))
            write_json(path/"study.json", note)
            with self.assertRaises(ValueError):
                b.verified(path, path)
            with patch.object(b, "LOCK", checksum):
                self.assertEqual(b.verified(path, path), rows)
                for change in [dict(weights={}), dict(lock="other"), dict(platform=dict(threads=8)),
                               dict(release="other"), dict(register={})]:
                    write_json(path/"study.json", dict(note, **change))
                    with self.assertRaises(ValueError):
                        b.verified(path, path)
                write_json(path/"study.json", note)
                data.write_text(export(rows[1:]))
                with self.assertRaises(ValueError):
                    b.verified(path, path)
