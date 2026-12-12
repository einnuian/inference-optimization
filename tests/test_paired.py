import json
from pathlib import Path
import tempfile
import unittest

from training.reuse.paired import DATA_SHA, TARGET, export, load, sha_file, summarize, validate


def row(idx, group, length=3, panel="selection"):
    def model(hit):
        return dict(hits=hit, base_hits=0, same_first=1, kl=[1.2, 2.1, .9],
                    forced=[int(hit > 0), 1, 1], first_rank=1)
    return dict(id=str(idx), group=str(group), panel=panel, recorded=3, agreement=1,
                length=length, first_prob=.6, models={"dspark": model(length), "new": model(0)})


def write(folder, batch, replay=None):
    pred = folder/"predictions.jsonl"
    pred.write_text("".join(json.dumps(r)+"\n" for r in batch))
    revisions = {n: "abc" for n in batch[0]["models"]}
    receipt = folder/"complete.json"
    receipt.write_text(json.dumps(dict(teacher=TARGET, data=DATA_SHA, sha256=sha_file(pred),
                                       revisions=revisions, summary=validate(batch, revisions),
                                       replay=replay)))
    return sha_file(receipt)


class Pairs(unittest.TestCase):
    def test_cluster_resampling_and_eligibility(self):
        batch = [row(0, 1), row(1, 1, 1), row(2, 2), row(3, 3, panel="additional")]
        results = summarize(batch, trials=200)
        by_name = {r["metric"]: r for r in results if r["panel"] == "selection" and r["model"] == "new"}
        self.assertEqual(by_name["prefix_1"]["groups"], 2)
        self.assertEqual(by_name["prefix_1"]["n"], 3)
        self.assertEqual(by_name["prefix_2"]["n"], 2)
        self.assertEqual(by_name["prefix_2"]["high"], -1.)
        self.assertEqual(by_name["forced_2"]["total"], 3.)
        self.assertEqual(by_name["rank_le_2"]["total"], 3.)
        self.assertAlmostEqual(by_name["matched_prefix"]["difference"], -7/3)
        self.assertEqual(by_name["matched_prefix"]["high"], -2.)
        self.assertEqual(export(results), export(summarize(batch, trials=200)))
        self.assertNotIn("first_prob", export(results))

    def test_overlap_and_bad_scores(self):
        items = [row(0, 1), row(1, 1, panel="additional")]
        with self.assertRaises(ValueError):
            validate(items, ["dspark", "new"])
        items[1]["group"] = "2"
        items[0]["models"]["new"]["hits"] = 4
        with self.assertRaises(ValueError):
            validate(items, ["dspark", "new"])

    def test_replay_pairing_and_integrity(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td)/"original", Path(td)/"replay"
            a.mkdir()
            b.mkdir()
            receipt = write(a, [row(0, 1)])
            other = row(0, 1)
            other["models"] = {"control": other["models"]["new"]}
            write(b, [other], receipt)
            self.assertEqual(set(load([a, b])[0]["models"]), {"dspark", "new", "control"})
            with self.assertRaises(ValueError):
                load([a, b, b])
            other["first_prob"] = .9
            write(b, [other], receipt)
            with self.assertRaises(ValueError):
                load([a, b])
            (a/"predictions.jsonl").write_text("")
            with self.assertRaises(ValueError):
                load([a])
