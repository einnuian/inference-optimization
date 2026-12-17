import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from training import corpus_overlap, corpus_sources
from training import screen_generated as sg


REV = "d" * 40
TEST = "One sealed text from a registered benchmark."
POLICY = dict(model_id="Qwen/Qwen3-8B", policy={"enable_thinking": False}, stop_token_ids=[1],
              script_sha256="pinned", runtime={"transformers":"fixture"})


class Tokenizer:
    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert skip_special_tokens and not clean_up_tokenization_spaces
        return TEST if ids == [77] else "A new answer."


def archive(root, label, split, file_sha, records, shard):
    d = root / label
    d.mkdir()
    turns = []
    for ordinal, cid, grp, tok in records:
        turns.append(dict(id=f"{cid}/assistant/1", conversation_id=cid, group_id=grp, source="fixture",
                          split=split, turn_index=1, conversation_index=ordinal, target_revision=REV,
                          tokenizer_revision=REV, prompt_ids=[77], completion_ids=[tok],
                          assistant_loss_mask=[0,1]))
    data = b"".join(sg.encode(row) + b"\n" for row in turns)
    (d / "turns.jsonl").write_bytes(data)
    (d / "skips.jsonl").write_bytes(b"")
    ident = dict(**POLICY, revision=REV, tokenizer_files={"tokenizer.json":"tok"}, split=split,
                 corpus_manifest_sha256="corpus", source_sha256=file_sha, start_index=0, stop_index=None,
                 num_shards=2 if shard is not None else 1, shard_index=shard or 0)
    manifest = dict(identity=ident, conversations=len({t["conversation_id"] for t in turns}),
                    counts=dict(generated=len(turns),skipped=0),
                    files={n:corpus_sources.sha_file(d / n) for n in ("turns.jsonl","skips.jsonl")})
    (d / "manifest.json").write_bytes(sg.encode(manifest))
    return d


class GeneratedScreenTest(unittest.TestCase):
    def test_first_manifest_must_follow_the_registered_generator_policy(self):
        versions = {"vllm":"0.25.1", "torch":"fixture", "transformers":"fixture"}
        expected = dict(model_id="Qwen/Qwen3-8B", policy=sg.regenerate_turns.POLICY,
                        stop_token_ids=[1,2], script_sha256=sg.GENERATOR_SHA256, runtime=versions)
        self.assertEqual(sg.registered_policy(expected, "Qwen/Qwen3-8B", [1,2], versions), expected)
        for key, value in (("model_id","other"), ("policy",{"temperature":0.0}),
                           ("stop_token_ids",[1]), ("script_sha256","0"*64), ("runtime",{})):
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "registered generator"):
                sg.registered_policy({**expected,key:value}, "Qwen/Qwen3-8B", [1,2], versions)

    def test_cross_shard_exclusion_preserves_bytes_order_splits_and_cumulative_evidence(self):
        splits = list(sg.SPLITS)
        core = dict(target_revision=REV, tokenizer_files={"tokenizer.json":"tok"},corpus_manifest_sha256="corpus",
                    generation_policy=POLICY)
        idx = corpus_overlap.EvaluationIndex()
        idx.add(TEST, "heldout/anchor")
        idx.build()
        with tempfile.TemporaryDirectory() as tmp, sqlite3.connect(":memory:") as db:
            root = Path(tmp)
            sources = {
                "train": [("a","family"),("b","survivor1"),("x","survivor2"),("c","family")],
                "validation_selection":[("vs","vs-group")], "validation_calibration":[("vc","vc-group")]}
            manifest = dict(files={})
            paths = {}
            for split, values in sources.items():
                name = (sg.SPLITS[split] if split != "train" else "train-10k") + ".jsonl"
                data = b"".join(sg.encode(dict(id=c,conversation_id=c,group_id=g,source="fixture",split=split,
                    original_conversations=[{"from":"human","value":"question"},{"from":"gpt","value":"old answer"}]))
                    + b"\n" for c,g in values)
                (root / name).write_bytes(data)
                paths[split] = manifest["files"][name] = corpus_sources.sha_file(root / name)
            # The first export visited contains the safe family member; another shard later supplies the witness.
            d0 = archive(root,"shard0","train",paths["train"],[(2,"x","survivor2",8),(0,"a","family",8)],0)
            d1 = archive(root,"shard1","train",paths["train"],[(3,"c","family",77),(1,"b","survivor1",8)],1)
            ds = archive(root,"selection","validation_selection",paths["validation_selection"],[(0,"vs","vs-group",8)],None)
            dc = archive(root,"calibration","validation_calibration",paths["validation_calibration"],[(0,"vc","vc-group",8)],None)
            sg.create_tables(db); sg.register_corpus(db, root, manifest, "10k", splits)
            exports = []
            for d in [d0,d1,ds,dc]:
                _, sha = sg.read_manifest(d/"manifest.json")
                exports.append(sg.scan_export(db,d,sha,core,manifest,"10k",splits,Tokenizer(),idx,"fixture"))
            prior = root / "screened"
            prior.mkdir()
            totals = sg.emit(db,prior,splits)
            raw_b = (d1/"turns.jsonl").read_bytes().splitlines(keepends=True)[1]
            raw_x = (d0/"turns.jsonl").read_bytes().splitlines(keepends=True)[0]
            self.assertEqual((prior/"train.jsonl").read_bytes(),raw_b + raw_x)
            self.assertEqual(totals["train"]["excluded_turns"],2)
            self.assertEqual(totals["train"]["completion_tokens"],2)
            for split, d in [("validation_selection",ds),("validation_calibration",dc)]:
                self.assertEqual((prior/(sg.SPLITS[split]+".jsonl")).read_bytes(),(d/"turns.jsonl").read_bytes())
            removed = [json.loads(v) for v in (prior/"excluded-turns.jsonl").read_text().splitlines()]
            self.assertEqual([r["turn_id"] for r in removed],["a/assistant/1","c/assistant/1"])
            self.assertTrue(all(r["first_witness"]["turn_id"]=="c/assistant/1" for r in removed))
            old = dict(core=core,rung="10k",splits=splits,generation_exports=exports,
                       files={p.name:corpus_sources.sha_file(p) for p in prior.iterdir()})
            (prior/"manifest.json").write_bytes(sg.encode(old))
            with sqlite3.connect(":memory:") as new:
                sg.create_tables(new)
                paths_from_prior = {}
                with self.assertRaisesRegex(ValueError, "immediately preceding"):
                    sg.load_previous(new, prior, core, "full", paths_from_prior, splits)
                sg.load_previous(new, prior, core, "100k", paths_from_prior, splits)
                self.assertEqual(set(paths_from_prior.values()), {d0,d1,ds,dc})
                self.assertEqual(new.execute("SELECT grp FROM blocked").fetchall(),[("family",)])
                self.assertEqual(new.execute("SELECT count(*) FROM prior_turns").fetchone()[0],4)
            incomplete = root / "incomplete"
            incomplete.mkdir()
            db.execute("DELETE FROM observed WHERE cid='vs'")
            with self.assertRaisesRegex(ValueError,"Missing a generated turn"):
                sg.emit(db,incomplete,splits)

    def test_user_only_skip_is_accounted_without_an_assistant_turn(self):
        idx = corpus_overlap.EvaluationIndex()
        idx.add(TEST, "heldout/1")
        idx.build()
        core = dict(target_revision=REV,tokenizer_files={"tokenizer.json":"tok"},
                    corpus_manifest_sha256="corpus",generation_policy=POLICY)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            source=root/"train-10k.jsonl"
            source.write_text("".join(json.dumps(dict(id=cid,conversation_id=cid,group_id=cid,source="fixture",
                  split="train",original_conversations=turns))+"\n" for cid,turns in [
                      ("skip",[{"from":"human","value":"A question without an answer."}]),
                      ("keep",[{"from":"human","value":"A question."},{"from":"gpt","value":"Answer."}])]))
            sha=corpus_sources.sha_file(source)
            corpus={"files":{source.name:sha}}
            d=archive(root,"generated","train",sha,[(1,"keep","keep",8)],None)
            manifest,_=sg.read_manifest(d/"manifest.json")
            for reason,valid in [("overlong-prompt",False),("no-original-assistant-slot",True)]:
                (d/"skips.jsonl").write_bytes(sg.encode({"conversation_id":"skip","reason":reason})+b"\n")
                manifest["files"]["skips.jsonl"]=corpus_sources.sha_file(d/"skips.jsonl")
                manifest.update(conversations=2,counts={"generated":1,"skipped":1})
                (d/"manifest.json").write_bytes(sg.encode(manifest))
                with sqlite3.connect(":memory:") as db:
                    sg.create_tables(db)
                    sg.register_corpus(db,root,corpus,"10k",["train"])
                    _,msha=sg.read_manifest(d/"manifest.json")
                    args=(db,d,msha,core,corpus,"10k",["train"],Tokenizer(),idx,"fixture")
                    if valid:
                        sg.scan_export(*args)
                        out=root/"clean"
                        out.mkdir()
                        stats=sg.emit(db,out,["train"])["train"]
                        self.assertEqual(stats["registered_conversations"],2)
                        self.assertEqual(stats["generation_skips"],1)
                        self.assertEqual(stats["surviving_turns"],1)
                        self.assertEqual(json.loads((out/"generation-skips.jsonl").read_text())["turn_index"],-1)
                    else:
                        with self.assertRaisesRegex(ValueError,"no-assistant skip"):
                            sg.scan_export(*args)

    def test_test_split_is_rejected_before_turns_are_opened(self):
        with tempfile.TemporaryDirectory() as tmp, sqlite3.connect(":memory:") as db:
            d=Path(tmp)
            (d/"manifest.json").write_text(json.dumps({"identity":{"split":"test"}}))
            _,sha=sg.read_manifest(d/"manifest.json")
            with self.assertRaisesRegex(ValueError,"exclude this generation export"):
                sg.scan_export(db,d,sha,{},{},"full",["train"],None,None,"fixture")


if __name__ == "__main__":
    unittest.main()
