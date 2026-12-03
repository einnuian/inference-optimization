"""Prepare reproducible disjoint conversation splits from verified OpenPerfectBlend shards."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import groupby
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import zlib

if __package__:
    from . import corpus_sources as source
    from .corpus_speed import index_speed
    from .corpus_overlap import EvaluationIndex, Groups, digest, normalized
else:
    import corpus_sources as source
    from corpus_speed import index_speed
    from corpus_overlap import EvaluationIndex, Groups, digest, normalized


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def index_evaluations(bench, cache, speed_dir=None):
    index = EvaluationIndex()
    coverage = []
    for path, checksum, expected, kind, key in source.evaluation_files(bench, cache):
        if source.sha_file(path) != checksum:
            raise ValueError(f"Benchmark checksum failed: {path}")
        count = turns = 0
        for i, row in enumerate(source.rows_from(path)):
            texts = source.evaluation_turns(key, kind, row)
            if texts:
                count += 1
            for j, text in enumerate(texts):
                index.add(text, f"{key}/{path.name}/{i}/{j}")
                turns += 1
        if count != expected:
            raise ValueError(f"Expected {expected} {kind} rows for {key}, found {count}")
        coverage.append(dict(name=path.name, benchmark=key, kind=kind, sha256=checksum, rows=count, turns=turns))
    if sum(v["rows"] for v in coverage if v["kind"] == "prepared") != 2858:
        raise ValueError("Prepared benchmark files do not contain the registered 2,858 records.")
    if speed_dir is not None:
        coverage.extend(index_speed(index, speed_dir))
    index.build()
    return index, coverage


def index_upstream(db, cache, index):
    db.executescript("""
        CREATE TABLE upstream(source TEXT, prompt TEXT, family TEXT,
                              PRIMARY KEY(source,prompt,family)) WITHOUT ROWID;
        CREATE TABLE family_hits(family TEXT PRIMARY KEY, witness TEXT) WITHOUT ROWID;
        CREATE TABLE ui_witness(id TEXT, witness TEXT, PRIMARY KEY(id,witness)) WITHOUT ROWID;
        CREATE TABLE ui_parent(child TEXT, parent TEXT, PRIMARY KEY(child,parent)) WITHOUT ROWID;
    """)
    counts = Counter()
    for name, repo, _, filename, _ in source.UPSTREAM:
        if name == "metamath":
            originals = {}
            for row in source.rows_from(cache / name / filename):
                if not row.get("original_question"):
                    continue
                origin = normalized(row["original_question"])
                key = digest(origin)
                if key not in originals:
                    originals[key] = index.match(origin)
                query = normalized(row["query"])
                family = "text:" + key
                hit = originals[key] or index.match(query)
                if hit:
                    db.execute("INSERT OR IGNORE INTO family_hits VALUES(?,?)", (family, hit))
                db.execute("INSERT OR IGNORE INTO upstream VALUES(?,?,?)", (repo.casefold(), digest(query), family))
                counts[name] += 1
        else:
            for row in source.rows_from(cache / name / filename, ["instruction", "parent_id", "id"]):
                if not row.get("id"):
                    continue
                child = str(row["id"])
                instruction = normalized(row["instruction"])
                if row.get("parent_id"):
                    db.execute("INSERT OR IGNORE INTO ui_parent VALUES(?,?)", (child, str(row["parent_id"])))
                hit = index.match(instruction)
                if hit:
                    db.execute("INSERT OR IGNORE INTO ui_witness VALUES(?,?)", (child, hit))
                db.execute("INSERT OR IGNORE INTO upstream VALUES(?,?,?)",
                           (repo.casefold(), digest(instruction), "ui:" + child))
                counts[name] += 1
        db.commit()
    # Carry a witness up to each ancestor. A different surviving branch can then
    # recover the witness through its shared ancestry when the matching branch
    # itself was removed from the published blend.
    db.execute("""
        WITH RECURSIVE evidence(id,witness) AS (
            SELECT id,witness FROM ui_witness
            UNION SELECT parent,witness FROM ui_parent JOIN evidence ON child=evidence.id
        ) INSERT INTO family_hits SELECT 'ui:' || id, MIN(witness) FROM evidence GROUP BY id
    """)
    db.commit()
    return dict(counts)


def upstream_family(db, source_name, first):
    keys = []
    prompt_hash = digest(first)
    for (family,) in db.execute("SELECT family FROM upstream WHERE source=? AND prompt=?",
                                (source_name.casefold(), prompt_hash)):
        keys.append(family)
        if family.startswith("ui:"):
            # Recursive UNION also terminates when original IDs contain a cycle.
            rows = db.execute("""
                WITH RECURSIVE ancestors(id) AS (
                    VALUES(?) UNION SELECT parent FROM ui_parent JOIN ancestors ON child=ancestors.id
                ) SELECT id FROM ancestors
            """, (family[3:],))
            keys.extend("ui:" + parent for (parent,) in rows)
    keys = sorted(set(keys))
    for family in [*keys, "text:" + prompt_hash]:
        hit = db.execute("SELECT witness FROM family_hits WHERE family=?", (family,)).fetchone()
        if hit:
            return keys, hit[0]
    return keys, None


def inspect_conversation(turns):
    roles = {"human": "user", "user": "user", "system": "system", "gpt": "assistant", "assistant": "assistant"}
    messages = []
    for turn in turns or []:
        if not isinstance(turn, dict) or turn.get("from") not in roles or not isinstance(turn.get("value"), str):
            return None, "invalid-turn"
        messages.append({"role": roles[turn["from"]], "content": turn["value"]})
    # Every generation step consumes a user turn, with an optional original system prefix.
    start = 0
    while start < len(messages) and messages[start]["role"] == "system":
        start += 1
    if start == len(messages):
        return None, "missing-user"
    for i, msg in enumerate(messages[start:]):
        if msg["role"] != ("user" if i % 2 == 0 else "assistant"):
            return None, "irregular-role-order"
        if msg["role"] == "user" and not msg["content"].strip():
            return None, "empty-user"
    return messages[:start + 1], None


def ingest(db, rows, index, groups, family_lookup):
    db.executescript("""
        CREATE TABLE records(i INTEGER PRIMARY KEY, locator TEXT, source TEXT, fingerprint TEXT, reason TEXT,
                             families TEXT, group_id TEXT, split TEXT, ordering TEXT, record BLOB, raw_hash TEXT, prompt_hash TEXT, length_bin TEXT);
        CREATE INDEX fingerprints ON records(fingerprint,i);
    """)
    counts = Counter()
    derived = {v[1].casefold() for v in source.UPSTREAM}
    for n, (locator, row) in enumerate(rows, 1):
        origins, hit = [], None
        turns = row["conversations"]
        raw_hash = digest(compact(turns))
        prefix, reason = inspect_conversation(turns)
        groups.add(n)
        fingerprint = prompt_hash = None
        payload = None
        length_bin = None
        if prefix:
            prompt = prefix[-1]["content"]
            prompt_hash = digest(prompt)
            first = normalized(prompt)
            length_bin = prompt_length_bin(len(first.split()))
            origins, hit = family_lookup(row["source"], first)
            if row["source"].casefold() in derived and not origins:
                reason = "missing-upstream-family"
            for family in origins:
                groups.alias(n, family)
            # Link the exact upstream original to the same text anywhere else in the blend.
            prompt_family = "text:" + digest(first)
            if not origins:
                origins = [prompt_family]
            groups.alias(n, prompt_family)
            groups.prompt(n, first)
            inputs = []
            for turn in turns:
                text = normalized(turn["value"])
                if not hit and text:
                    hit = index.match(text)
                role = turn["from"]
                if role in {"human", "user", "system"}:
                    inputs.append(("system" if role == "system" else "user", text))
                if role in {"human", "user"} and text != first and len(set(text.split())) >= 12:
                    groups.prompt(n, text)
            fingerprint = digest(compact(inputs))
            if hit:
                reason = "evaluation:" + hit
            payload = zlib.compress(compact(dict(id=locator, conversation_id=locator, source=row["source"],
                                                  prompt=prompt, messages=prefix, original_conversations=turns,
                                                  conversation_sha256=raw_hash, prompt_sha256=prompt_hash,
                                                  input_sequence_sha256=fingerprint)).encode(), 1)
        db.execute("INSERT INTO records VALUES(?,?,?,?,?,?,NULL,NULL,?,?,?,?,?)",
                   (n, locator, row["source"], fingerprint, reason, compact(origins),
                    digest("42/order/" + locator), payload, raw_hash, prompt_hash, length_bin))
        counts[reason.split(":", 1)[0] if reason else "candidate"] += 1
        if n % 10000 == 0:
            db.commit()
            print(f"Ingested {n:,} conversations", flush=True)
    db.commit()
    return counts


SPLIT_WEIGHTS = {"train": 36, "validation_selection": 1, "validation_calibration": 1, "test": 2}


def prompt_length_bin(length):
    # Length in normalized words and punctuation tokens before target tokenization.
    if length < 32:
        return "0-31"
    if length < 128:
        return "32-127"
    if length < 512:
        return "128-511"
    return "512+"


def stratify(db):
    db.create_function("split_order", 1, lambda gid: digest("42/split/" + gid), deterministic=True)
    db.executescript("""
        CREATE TABLE strata AS SELECT group_id, source, length_bin, COUNT(*) AS n FROM records
            WHERE reason IS NULL GROUP BY group_id,source,length_bin;
        CREATE UNIQUE INDEX stratum_member ON strata(group_id, source, length_bin);
        CREATE TABLE allocations(group_id TEXT PRIMARY KEY, split TEXT, primary_source TEXT,
            primary_length TEXT, n INTEGER, ordering TEXT, ordinal INTEGER) WITHOUT ROWID;
        CREATE TABLE group_sizes AS SELECT group_id, SUM(n) AS n, split_order(group_id) AS seed_order
            FROM strata GROUP BY group_id;
        CREATE UNIQUE INDEX group_size ON group_sizes(group_id);
    """)
    totals = {(src, length): n for src, length, n in db.execute(
        "SELECT source,length_bin,SUM(n) FROM strata GROUP BY source,length_bin")}
    assigned = {split: Counter() for split in SPLIT_WEIGHTS}
    cursor = db.execute("""
        SELECT s.group_id,s.source,s.length_bin,s.n FROM strata s JOIN group_sizes g USING(group_id)
        ORDER BY g.n DESC, g.seed_order, s.group_id, s.source, s.length_bin
    """)
    for gid, members in groupby(cursor, key=lambda r: r[0]):
        counts = {(src, length): n for _, src, length, n in members}
        # Assign the entire group to minimize the increase in the Pearson discrepancy
        # across source/length cells, relative to the requested split proportions.
        def cost(split):
            return sum(n * (2 * assigned[split][cell] + n) / (totals[cell] * SPLIT_WEIGHTS[split])
                       for cell, n in counts.items())
        split = min(SPLIT_WEIGHTS, key=cost)
        assigned[split].update(counts)
        primary = min(counts, key=lambda k: (-counts[k], k))
        db.execute("INSERT INTO allocations VALUES(?,?,?,?,?,?,NULL)",
                   (gid, split, *primary, sum(counts.values()), digest("42/order-group/" + gid)))

    # Center each group's interval within its cumulative primary-stratum share.
    # Merging on that coordinate interleaves differently sized source/length strata.
    db.executescript("""
        CREATE TABLE interleaved AS
          WITH positions AS (
            SELECT group_id,split,ordering,
              (SUM(n) OVER (PARTITION BY split,primary_source,primary_length ORDER BY ordering,group_id)
               - 0.5*n) / SUM(n) OVER (PARTITION BY split,primary_source,primary_length) AS position
            FROM allocations)
          SELECT group_id, ROW_NUMBER() OVER (PARTITION BY split ORDER BY position,ordering,group_id)
            AS ordinal FROM positions;
        CREATE UNIQUE INDEX group_ordinal ON interleaved(group_id);
        UPDATE allocations SET ordinal=(SELECT ordinal FROM interleaved i WHERE i.group_id=allocations.group_id);
        UPDATE records SET split=(SELECT split FROM allocations WHERE allocations.group_id=records.group_id)
            WHERE reason IS NULL;
        CREATE INDEX ordered_groups ON allocations(split,ordinal);
        CREATE INDEX ordered_members ON records(group_id,ordering,i) WHERE reason IS NULL;
    """)


def assign(db, groups):
    db.execute("CREATE TABLE blocked(group_id TEXT PRIMARY KEY, witness TEXT) WITHOUT ROWID")
    for i, locator, reason in db.execute("SELECT i,locator,reason FROM records ORDER BY i"):
        root = groups.root(i)
        representative = locator if root == i else db.execute("SELECT locator FROM records WHERE i=?", (root,)).fetchone()[0]
        group = digest("group/" + representative)
        db.execute("UPDATE records SET group_id=? WHERE i=?", (group, i))
        if reason and reason.startswith("evaluation:"):
            db.execute("INSERT OR IGNORE INTO blocked VALUES(?,?)", (group, reason))
    db.execute("""UPDATE records SET reason=(SELECT witness FROM blocked WHERE blocked.group_id=records.group_id)
                  WHERE group_id IN (SELECT group_id FROM blocked) AND reason IS NULL""")
    # Retain one eligible exemplar per identical normalized system/user sequence.
    db.execute("""UPDATE records SET reason='duplicate-input-sequence' WHERE reason IS NULL AND i NOT IN
                  (SELECT MIN(i) FROM records WHERE reason IS NULL GROUP BY fingerprint)""")
    stratify(db)
    db.commit()


NAMES = {"train": "train-full", "validation_selection": "validation-selection",
         "validation_calibration": "validation-calibration", "test": "test"}


def export(db, directory, small=10000, medium=100000):
    paths = [f"{name}.jsonl" for name in [*NAMES.values(), "train-10k", "train-100k"]]
    counts = Counter()
    sizes = Counter()
    source_counts = Counter()
    with ExitStack() as stack:
        streams = {n: stack.enter_context((directory / n).open("wb")) for n in paths}
        audit = stack.enter_context(gzip.open(directory / "disposition.jsonl.gz", "wt", compresslevel=1, encoding="utf-8"))
        for locator, group, split, src, families, reason, raw_hash, prompt_hash, fingerprint in db.execute(
                "SELECT locator,group_id,split,source,families,reason,raw_hash,prompt_hash,fingerprint FROM records ORDER BY i"):
            audit.write(compact(dict(id=locator, group_id=group, source=src, source_family_ids=json.loads(families),
                                     split=None if reason else split, reason=reason or "included",
                                     conversation_sha256=raw_hash, prompt_sha256=prompt_hash, input_sequence_sha256=fingerprint)) + "\n")
            counts[(reason or "included").split(":", 1)[0]] += 1
        nested_sizes = Counter()
        nested_groups = Counter()
        nested_strata = Counter()
        full_strata = Counter()
        for split, group, ordinal in db.execute(
                "SELECT split,group_id,ordinal FROM allocations ORDER BY split,ordinal"):
            targets = []
            if split == "train":
                # Include every retained member of the group that crosses each target.
                for cap, name in ((small, "train-10k"), (medium, "train-100k")):
                    if sizes["train"] < cap:
                        targets.append(name)
                        nested_groups[name] += 1
            for families, payload, length_bin in db.execute(
                    "SELECT families,record,length_bin FROM records WHERE group_id=? AND reason IS NULL "
                    "ORDER BY ordering,i", (group,)):
                row = json.loads(zlib.decompress(payload))
                row.update(group_id=group, split=split, source_family_ids=json.loads(families),
                           prompt_length_bin=length_bin)
                serialized = (compact(row) + "\n").encode()
                streams[NAMES[split] + ".jsonl"].write(serialized)
                sizes[split] += 1
                source_counts[(row["source"], split)] += 1
                full_strata[(split, row["source"], length_bin)] += 1
                for name in targets:
                    streams[name + ".jsonl"].write(serialized)
                    nested_sizes[name] += 1
                    nested_strata[(name, row["source"], length_bin)] += 1
    groups = dict(db.execute("SELECT split,COUNT(DISTINCT group_id) FROM records WHERE reason IS NULL GROUP BY split"))
    reasons = db.execute("SELECT source,COALESCE(reason,'included'),COUNT(*) FROM records GROUP BY source,reason")
    by_source = Counter()
    for src, reason, count in reasons:
        by_source[(src, reason.split(":", 1)[0])] += count
    return dict(dispositions=dict(counts), split_rows=dict(sizes), split_groups=groups,
                nested_rows=dict(nested_sizes), nested_groups=dict(nested_groups),
                split_strata_rows={"/".join(key): n for key, n in sorted(full_strata.items())},
                nested_strata_rows={"/".join(key): n for key, n in sorted(nested_strata.items())},
                source_dispositions={f"{src}/{why}": n for (src, why), n in sorted(by_source.items())},
                source_split_rows={f"{src}/{split}": n for (src, split), n in sorted(source_counts.items())},
                files={p: source.sha_file(directory / p) for p in paths})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "benchmarks", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--speed-dir", type=Path, help="NVIDIA raw-format hydrated files for the five registered configs.")
    parser.add_argument("--scratch", type=Path, help="Use a local SSD for the temporary SQLite index.")
    parser.add_argument("--coverage", choices=("provisional", "final"), required=True)
    args = parser.parse_args()
    if args.coverage == "final" and args.speed_dir is None:
        parser.error("Final preparation requires hydrated SPEED files via --speed-dir")
    if args.output.exists():
        raise SystemExit(f"Output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    inventory = list(source.artifact_inventory(args.benchmarks))
    source.acquire(args.cache, inventory, False)
    index, coverage = index_evaluations(args.benchmarks, args.cache, args.speed_dir)
    with tempfile.TemporaryDirectory(dir=args.scratch) as scratch, tempfile.TemporaryDirectory(dir=args.output.parent) as staging:
        destination = Path(staging) / "corpus"
        destination.mkdir()
        with sqlite3.connect(Path(scratch) / "groups.sqlite") as db:
            db.executescript("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA temp_store=FILE; PRAGMA cache_size=-131072;")
            upstream = index_upstream(db, args.cache, index)
            groups = Groups(db)
            counters = ingest(db, source.training_rows(args.cache), index, groups, lambda src, v: upstream_family(db, src, v))
            if sum(counters.values()) != source.EXPECTED_ROWS:
                raise ValueError(f"Unexpected source row count: {sum(counters.values())}")
            assign(db, groups)
            report = export(db, destination)
            if report["split_rows"].get("train", 0) < 100000 or len(report["split_rows"]) != 4:
                raise ValueError(f"Incomplete registered splits: {report['split_rows']}")
        report.update(coverage_status=("registered-native-protocol" if args.coverage == "final" else ("provisional-pilot-with-SPEED-Bench" if args.speed_dir else "provisional-pilot-without-SPEED-Bench")),
                      seed=42, source_revision=source.REVISION, source_rows=source.EXPECTED_ROWS,
                      corpus_inventory=inventory, evaluation_coverage=coverage, upstream_rows_indexed=upstream,
                      source_ingestion=dict(counters), verified_near_edges=groups.near_edges,
                      saturated_training_buckets=len(groups.saturated), evaluation_unique_texts=len(index.records),
                      family_coverage="MetaMathQA joins normalized queries to upstream original questions. UltraInteract joins instructions to upstream parents and ancestors. Other sources use observed prompt groups.",
                      lexical_screen="Exact normalized text, contiguous inclusion, and verified trigram overlap on lexical candidates. Four low-CRC five-token shingles retrieve near candidates. Training bins saturate at 64 prompts. Later user turns with 12 distinct tokens enter the training grouping index. Rewordings can escape these tests.",
                      split_policy="Assign intact families largest first to approximate 90/2.5/2.5/5 percent in each source and first-user prompt length cell. Source acts as a task proxy. Length counts normalized words and punctuation. Within each split, seed 42 orders groups within their largest source/length cell, then interleaves cells by their cumulative row share. Nested prefixes include the entire boundary family. The manifest reports all realized counts.")
        (destination / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        destination.rename(args.output)


if __name__ == "__main__":
    main()
