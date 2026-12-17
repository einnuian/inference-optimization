"""Screen regenerated assistant answers and publish one shared group-filtered training export."""
from __future__ import annotations

import argparse
from collections import Counter, OrderedDict
from contextlib import ExitStack
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import sqlite3
import tempfile

if __package__:
    from . import corpus_overlap, corpus_sources, corpus_speed, prepare_corpus, regenerate_turns
    from .regenerated_rows import validate_turn
else:
    import corpus_overlap, corpus_sources, corpus_speed, prepare_corpus, regenerate_turns
    from regenerated_rows import validate_turn


SPLITS = {"train": "train", "validation_selection": "validation-selection", "validation_calibration": "validation-calibration"}
RUNGS = ("10k", "100k", "full")
SCREEN_VERSION = 1
GENERATOR_SHA256 = "7cb2d93d8273c4110c6b57cd3e8b602184f290494fd7a4b64bb871727789c421"
PREPARATION_SOURCES = {
    "corpus_sources.py": "c4fad81c87f702dca3c1e482b0131fbf412915194d87cf6a35174cf9dd2314fe",
    "corpus_speed.py": "a0158252e926c30927fac4fda1ff14ec77f9c29f4e3fb06ecabdedbe96477b12",
    "corpus_overlap.py": "14b14994c57522ad51b518841c3eb8b2fef00acff219dd4bbae9af8671ae99d6",
    "prepare_corpus.py": "f74bb5cc931ef95a857764df0b01384cf57f0a7ef7823597dc836e4788785181",
}


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def read_manifest(path):
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def checked_lines(path, checksum):
    hashed = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            hashed.update(line)
            yield line
    if hashed.hexdigest() != checksum:
        raise ValueError(f"Registered file checksum differs: {path}")


def create_tables(db):
    db.executescript("""
        PRAGMA temp_store=FILE;
        PRAGMA cache_size=-65536;
        CREATE TABLE conversations(cid TEXT PRIMARY KEY, grp TEXT, src TEXT, split TEXT, ordinal INTEGER,
                                   slots TEXT, slot_count INTEGER, UNIQUE(split,ordinal)) WITHOUT ROWID;
        CREATE TABLE source_files(id INTEGER PRIMARY KEY, path TEXT);
        CREATE TABLE observed(cid TEXT, pos INTEGER, sha TEXT, file_id INTEGER, byte_offset INTEGER,
                              line_size INTEGER, raw_hash BLOB, n_prompt INTEGER, n_answer INTEGER, skip TEXT,
                              PRIMARY KEY(cid,pos)) WITHOUT ROWID;
        CREATE TABLE blocked(grp TEXT PRIMARY KEY, evidence TEXT) WITHOUT ROWID;
        CREATE TABLE evidence(grp TEXT, cid TEXT, pos INTEGER, witness TEXT,
                              PRIMARY KEY(grp,cid,pos,witness)) WITHOUT ROWID;
        CREATE TABLE prior_turns(cid TEXT, pos INTEGER, grp TEXT, PRIMARY KEY(cid,pos)) WITHOUT ROWID;
        CREATE TABLE shard_seen(cid TEXT PRIMARY KEY) WITHOUT ROWID;
    """)


def register_corpus(db, corpus_dir, manifest, rung, splits):
    for split in splits:
        name = (f"train-{rung}" if split == "train" else SPLITS[split]) + ".jsonl"
        expected = manifest["files"][name]
        for i, line in enumerate(checked_lines(corpus_dir / name, expected)):
            row = json.loads(line)
            if row["split"] != split or row["conversation_id"] != row["id"]:
                raise ValueError(f"Unexpected canonical split or conversation at {name}/{i}")
            slots = [j for j, m in enumerate(row["original_conversations"]) if m["from"] in {"gpt", "assistant"}]
            db.execute("INSERT INTO conversations(cid,grp,src,split,ordinal,slots,slot_count) VALUES(?,?,?,?,?,?,?)",
                       (row["id"], row["group_id"], row["source"], split, i, json.dumps(slots or [-1]), len(slots or [-1])))
    drift = db.execute("SELECT grp FROM conversations GROUP BY grp HAVING COUNT(DISTINCT split)>1 LIMIT 1").fetchone()
    if drift:
        raise ValueError(f"One registered family occurs in multiple splits: {drift[0]}")
    db.commit()


def blocked_once(db, group, witness):
    db.execute("INSERT OR IGNORE INTO blocked VALUES(?,?)", (group, encode(witness).decode()))


def load_previous(db, previous, core, rung, supplied, splits):
    manifest, sha = read_manifest(previous / "manifest.json")
    rung_delta = RUNGS.index(rung) - RUNGS.index(manifest["rung"])
    if manifest["core"] != core or rung_delta not in (0, 1):
        raise ValueError("Cumulative screening requires the same corpus, tokenizer and policy at the current or immediately preceding rung.")
    if not set(manifest["splits"]).issubset(splits):
        raise ValueError("Every previously published split must remain in the cumulative export.")
    for item in manifest["generation_exports"]:
        if item["manifest_sha256"] not in supplied:
            supplied[item["manifest_sha256"]] = Path(item["directory"])
    name = "excluded-groups.jsonl"
    for line in checked_lines(previous / name, manifest["files"][name]):
        row = json.loads(line)
        blocked_once(db, row["group_id"], row["first_witness"])
    for split in manifest["splits"]:
        name = SPLITS[split] + "-ids.jsonl"
        for line in checked_lines(previous / name, manifest["files"][name]):
            row = json.loads(line)
            pos = int(row["turn_id"].rsplit("/", 1)[-1])
            db.execute("INSERT INTO prior_turns VALUES(?,?,?)", (row["conversation_id"], pos, row["group_id"]))
    return sha


def policy_identity(identity):
    return {k:identity[k] for k in ("model_id", "policy", "stop_token_ids", "script_sha256", "runtime")}


def registered_policy(identity, model_id, stop_ids, runtime_versions):
    expected = dict(model_id=model_id, policy=regenerate_turns.POLICY,
                    stop_token_ids=[stop_ids] if isinstance(stop_ids, int) else stop_ids,
                    script_sha256=GENERATOR_SHA256, runtime=runtime_versions)
    if (corpus_sources.sha_file(Path(regenerate_turns.__file__)) != GENERATOR_SHA256
            or policy_identity(identity) != expected):
        raise ValueError("The generation manifest differs from the registered generator, snapshot or sampling policy.")
    return expected


def validate_identity(identity, core, manifest, split, rung, runtime):
    if policy_identity(identity) != core["generation_policy"]:
        raise ValueError("The generation policy or runtime changed across registered shards.")
    if identity["revision"] != core["target_revision"] or identity["tokenizer_files"] != core["tokenizer_files"]:
        raise ValueError("Generation uses a different teacher or tokenizer.")
    if identity["runtime"]["transformers"] != runtime:
        raise ValueError("Use the generation environment's Transformers version for completion decoding.")
    if identity["corpus_manifest_sha256"] != core["corpus_manifest_sha256"] or identity["split"] != split:
        raise ValueError("Generation belongs to a different corpus or split.")
    eligible = [f"train-{r}.jsonl" for r in RUNGS[:RUNGS.index(rung)+1]] if split == "train" else [SPLITS[split] + ".jsonl"]
    if identity["source_sha256"] not in {manifest["files"][name] for name in eligible}:
        raise ValueError("Generation source file is outside the selected rung and split.")


def scan_export(db, directory, expected_manifest, core, corpus, rung, splits, tokenizer, index, runtime):
    manifest, sha = read_manifest(directory / "manifest.json")
    if sha != expected_manifest:
        raise ValueError(f"Generation manifest changed: {directory}")
    identity = manifest["identity"]
    split = identity["split"]
    if split not in splits:
        raise ValueError(f"The declared screening splits exclude this generation export: {split}")
    validate_identity(identity, core, corpus, split, rung, runtime)
    db.execute("DELETE FROM shard_seen")
    counts = Counter()
    for outcome, name in (("generated", "turns.jsonl"), ("skipped", "skips.jsonl")):
        path = directory / name
        file_id = db.execute("INSERT INTO source_files(path) VALUES(?)", (str(path),)).lastrowid
        offset = 0
        for line in checked_lines(path, manifest["files"][name]):
            row = json.loads(line)
            cid, pos = row["conversation_id"], row.get("turn_index", -1)
            info = db.execute("SELECT grp,src,split,ordinal,slots FROM conversations WHERE cid=?", (cid,)).fetchone()
            if not info or info[2] != split or pos not in json.loads(info[4]):
                raise ValueError(f"Unexpected source conversation, split or assistant position: {cid}/{pos}")
            group, src, _, ordinal, _ = info
            if pos == -1 and (outcome != "skipped" or row.get("reason") != "no-original-assistant-slot"):
                raise ValueError(f"User-only conversation requires its documented no-assistant skip: {cid}")
            if pos != -1 and outcome == "skipped" and row.get("reason") not in {
                    "overlong-prompt", "earlier-turn-exceeded-context"}:
                raise ValueError(f"Unexpected skip reason for original assistant slot: {cid}/{pos}")
            if ordinal < identity["start_index"] or (identity["stop_index"] is not None and ordinal >= identity["stop_index"]
                    ) or ordinal % identity["num_shards"] != identity["shard_index"]:
                raise ValueError(f"Turn falls outside its generation shard: {cid}/{pos}")
            counts[outcome] += 1
            db.execute("INSERT OR IGNORE INTO shard_seen VALUES(?)", (cid,))
            previous = db.execute("SELECT sha FROM observed WHERE cid=? AND pos=?", (cid, pos)).fetchone()
            content_hash = hashlib.sha256(encode(row)).hexdigest()
            if previous and previous[0] != content_hash:
                raise ValueError(f"Conflicting generated or skipped turn across input shards: {cid}/{pos}")
            if not previous:
                n_prompt = n_answer = 0
                skip = None
                if outcome == "generated":
                    validate_turn(row, split=split, revision=core["target_revision"])
                    if row["id"] != f"{cid}/assistant/{pos}" or row["group_id"] != group or row["source"] != src or row["conversation_index"] != ordinal:
                        raise ValueError(f"Generated turn lost its registered identity: {cid}/{pos}")
                    n_prompt, n_answer = len(row["prompt_ids"]), len(row["completion_ids"])
                    answer = tokenizer.decode(row["completion_ids"], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    value = corpus_overlap.normalized(answer)
                    hit = index.match(value) if value else None
                    if hit:
                        evidence = dict(turn_id=row["id"], benchmark_witness=hit,
                                        answer_text_sha256=hashlib.sha256(answer.encode()).hexdigest())
                        db.execute("INSERT INTO evidence VALUES(?,?,?,?)", (group, cid, pos, encode(evidence).decode()))
                        blocked_once(db, group, evidence)
                else:
                    skip = row["reason"]
                db.execute("INSERT INTO observed VALUES(?,?,?,?,?,?,?,?,?,?)",
                           (cid,pos,content_hash,file_id,offset,len(line),hashlib.sha256(line).digest(),n_prompt,n_answer,skip))
            offset += len(line)
    represented = db.execute("SELECT COUNT(*) FROM shard_seen").fetchone()[0]
    if represented != manifest["conversations"] or any(counts[k] != manifest["counts"][k] for k in ("generated", "skipped")):
        raise ValueError(f"Generation manifest counts disagree with the files: {directory}")
    db.commit()
    return dict(directory=str(directory), manifest_sha256=sha, split=split, conversations=represented, counts=dict(counts))


class Sources:
    def __init__(self, db):
        self.paths = dict(db.execute("SELECT id,path FROM source_files"))
        self.handles = OrderedDict()

    def read(self, file_id, offset, size, expected):
        stream = self.handles.pop(file_id, None)
        if stream is None:
            if len(self.handles) == 16:
                self.handles.popitem(last=False)[1].close()
            stream = Path(self.paths[file_id]).open("rb")
        self.handles[file_id] = stream
        stream.seek(offset)
        line = stream.read(size)
        if hashlib.sha256(line).digest() != expected:
            raise ValueError("A source turn changed after screening.")
        return line

    def close(self):
        for stream in self.handles.values():
            stream.close()


def emit(db, destination, splits):
    missing = db.execute("""
        SELECT c.cid FROM conversations c WHERE
        (SELECT COUNT(*) FROM observed o WHERE o.cid=c.cid) != c.slot_count LIMIT 1
    """).fetchone()
    if missing:
        raise ValueError(f"Missing a generated turn or recorded skip for conversation {missing[0]}")
    with (destination / "excluded-groups.jsonl").open("wb") as out:
        for gid, event in db.execute("SELECT grp,evidence FROM blocked ORDER BY grp"):
            out.write(encode(dict(group_id=gid, first_witness=json.loads(event))) + b"\n")
    with (destination / "matches.jsonl").open("wb") as out:
        for gid, event in db.execute("SELECT grp,witness FROM evidence ORDER BY grp,cid,pos,witness"):
            out.write(encode(dict(group_id=gid, **json.loads(event))) + b"\n")
    stats = {}
    with ExitStack() as stack:
        removed = stack.enter_context((destination / "excluded-turns.jsonl").open("wb"))
        skipped = stack.enter_context((destination / "generation-skips.jsonl").open("wb"))
        sources = Sources(db)
        stack.callback(sources.close)
        for split in splits:
            name = SPLITS[split]
            count = Counter()
            data = stack.enter_context((destination / (name + ".jsonl")).open("wb"))
            ids = stack.enter_context((destination / (name + "-ids.jsonl")).open("wb"))
            query = """
                SELECT c.cid,c.grp,o.pos,o.file_id,o.byte_offset,o.line_size,o.raw_hash,o.n_prompt,o.n_answer,o.skip,b.evidence
                FROM conversations c JOIN observed o USING(cid) LEFT JOIN blocked b ON c.grp=b.grp
                WHERE c.split=? ORDER BY c.ordinal,o.pos
            """
            last_seen = last_kept = None
            for cid,gid,pos,file_id,offset,size,raw_hash,n_prompt,n_answer,skip,excluded in db.execute(query,(split,)):
                if cid != last_seen:
                    count["registered_conversations"] += 1
                    last_seen = cid
                if skip:
                    count["generation_skips"] += 1
                    skipped.write(encode(dict(conversation_id=cid, turn_index=pos, group_id=gid, split=split, reason=skip)) + b"\n")
                    continue
                count["generated_turns"] += 1
                if excluded is not None:
                    count["excluded_turns"] += 1
                    removed.write(encode(dict(turn_id=f"{cid}/assistant/{pos}", group_id=gid, split=split,
                                              first_witness=json.loads(excluded))) + b"\n")
                    count["excluded_completion_tokens"] += n_answer
                    continue
                if cid != last_kept:
                    count["surviving_conversations"] += 1
                    last_kept = cid
                count["surviving_turns"] += 1
                count["prompt_tokens"] += n_prompt
                count["completion_tokens"] += n_answer
                data.write(sources.read(file_id,offset,size,raw_hash))
                ids.write(encode(dict(turn_id=f"{cid}/assistant/{pos}", conversation_id=cid, group_id=gid, split=split)) + b"\n")
            count["registered_groups"] = db.execute("SELECT COUNT(DISTINCT grp) FROM conversations WHERE split=?", (split,)).fetchone()[0]
            count["surviving_groups"] = db.execute("""SELECT COUNT(DISTINCT c.grp) FROM conversations c JOIN observed o USING(cid)
                WHERE c.split=? AND o.skip IS NULL AND c.grp NOT IN (SELECT grp FROM blocked)""", (split,)).fetchone()[0]
            count["excluded_groups"] = db.execute("""SELECT COUNT(DISTINCT c.grp) FROM conversations c JOIN blocked b ON c.grp=b.grp
                WHERE c.split=?""", (split,)).fetchone()[0]
            if not count["surviving_turns"]:
                raise ValueError(f"No surviving generated turns for the requested split: {split}")
            count["previously_retained_turns_now_excluded"] = db.execute("""
                SELECT COUNT(*) FROM prior_turns p JOIN blocked b ON p.grp=b.grp
                JOIN conversations c ON c.cid=p.cid WHERE c.split=?
            """, (split,)).fetchone()[0]
            stats[split] = dict(count)
    return stats


def screen(args):
    from transformers import AutoTokenizer
    if not args.previous and args.rung != "10k":
        raise ValueError("Larger nested rungs require the prior screened export to retain all known family exclusions.")
    corpus, corpus_sha = read_manifest(args.corpus / "manifest.json")
    if corpus.get("coverage_status") != "registered-native-protocol" and not args.provisional_pilot:
        raise ValueError("Study screening requires the verified five-config SPEED coverage manifest.")
    if args.provisional_pilot and args.rung != "10k":
        raise ValueError("Provisional coverage only applies to the initial pilot.")
    preparation_sources = {Path(m.__file__).name:corpus_sources.sha_file(Path(m.__file__)) for m in
                           (corpus_overlap, corpus_sources, corpus_speed, prepare_corpus)}
    if preparation_sources != PREPARATION_SOURCES:
        raise ValueError("The lexical screen or benchmark inventory code differs from the registered preparation programs.")
    index, coverage = prepare_corpus.index_evaluations(args.benchmarks, args.cache, args.speed_dir)
    if corpus["coverage_status"] == "registered-native-protocol":
        speed = {s["name"]:s["rows"] for s in coverage if s["kind"] == "speed" and s["revision"] == corpus_speed.REVISION}
        if speed != {name + ".jsonl": fields[0] for name,fields in corpus_speed.CONFIGS.items()}:
            raise ValueError("The final corpus requires all 7,024 pinned SPEED-Bench IDs.")
    if coverage != corpus["evaluation_coverage"]:
        raise ValueError("The frozen benchmark coverage differs from the source corpus screen.")
    snap, _ = read_manifest(args.snapshot)
    rev, model = snap["revision"], Path(snap["path"])
    if snap["model_id"] != "Qwen/Qwen3-8B" or not re.fullmatch(r"[0-9a-f]{40}", rev) or model.name != rev:
        raise ValueError("Expected the frozen Qwen3-8B snapshot.")
    required = {"tokenizer.json", "tokenizer_config.json", "generation_config.json"}
    assets = required | {"chat_template.jinja"}
    token_files = {p.name:corpus_sources.sha_file(p) for p in model.iterdir() if p.name in assets}
    expected_assets = {k:v for k,v in snap["verified_sha256"].items() if k in assets}
    if not required.issubset(token_files) or token_files != expected_assets:
        raise ValueError("Local tokenizer bytes differ from the independently verified snapshot.")
    versions = {k:importlib.metadata.version(k) for k in ("vllm", "transformers", "torch")}
    runtime = versions["transformers"]
    initial, _ = read_manifest(args.generation[0] / "manifest.json")
    stop_ids = json.loads((model / "generation_config.json").read_text())["eos_token_id"]
    policy = registered_policy(initial["identity"], snap["model_id"], stop_ids, versions)
    core = dict(format=SCREEN_VERSION, generation_policy=policy, corpus_manifest_sha256=corpus_sha, target_revision=rev,
                tokenizer_files=token_files, transformers=runtime, tokenizers=importlib.metadata.version("tokenizers"),
                frozen_benchmark_inventory_sha256=hashlib.sha256(encode(coverage)).hexdigest(),
                screening_sources=preparation_sources, screening_script_sha256=corpus_sources.sha_file(Path(__file__)))
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    supplied = {read_manifest(p / "manifest.json")[1]:p.resolve() for p in args.generation}
    splits = [s for s in SPLITS if s in args.splits]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise ValueError(f"Immutable screening export exists: {args.output}")
    with tempfile.TemporaryDirectory(dir=args.scratch) as scratch, tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        dest = Path(tmp) / "export"
        dest.mkdir()
        with sqlite3.connect(Path(scratch) / "screen.sqlite") as db:
            create_tables(db)
            register_corpus(db, args.corpus, corpus, args.rung, splits)
            prior_sha = load_previous(db,args.previous,core,args.rung,supplied,splits) if args.previous else None
            exports = [scan_export(db,p,manifest_sha,core,corpus,args.rung,splits,tokenizer,index,runtime)
                       for manifest_sha,p in sorted(supplied.items())]
            stats = emit(db,dest,splits)
        report = dict(core=core, rung=args.rung, coverage_status=corpus["coverage_status"], splits=splits,
                      generation_exports=exports, previous_manifest_sha256=prior_sha, totals=stats,
                      files={p.name:corpus_sources.sha_file(p) for p in sorted(dest.iterdir())})
        (dest / "manifest.json").write_bytes(encode(report) + b"\n")
        dest.rename(args.output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "benchmarks", "corpus", "snapshot", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--speed-dir", type=Path)
    p.add_argument("--scratch", type=Path)
    p.add_argument("--generation", type=Path, action="append", required=True)
    p.add_argument("--previous", type=Path, help="Retain prior exclusions and include all earlier raw exports.")
    p.add_argument("--rung", choices=RUNGS, required=True)
    p.add_argument("--splits", choices=tuple(SPLITS), nargs="+", default=list(SPLITS))
    p.add_argument("--provisional-pilot", action="store_true")
    screen(p.parse_args())


if __name__ == "__main__":
    main()
