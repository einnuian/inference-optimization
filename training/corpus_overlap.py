"""Find lexical overlap witnesses and join related source records on disk."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import re
import unicodedata
import zlib


TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
ANCHORS = 4
MAX_BUCKET = 64
MIN_NEAR_TOKENS = 12


def normalized(text):
    return " ".join(TOKEN.findall(unicodedata.normalize("NFKC", text).casefold()))


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def shingles(words, width):
    return {" ".join(words[i:i + width]) for i in range(len(words) - width + 1)}


def anchors(words):
    if len(words) < MIN_NEAR_TOKENS:
        return []
    keys = shingles(words, 5)
    return sorted(keys, key=lambda v: (zlib.crc32(v.encode()), v))[:ANCHORS]


@lru_cache(maxsize=4096)
def features(text):
    return shingles(text.split(), 3)


def similarity(left, right, allow_containment):
    if left == right:
        return "normalized-exact"
    lwords, rwords = left.split(), right.split()
    short, long = (left, right) if len(lwords) <= len(rwords) else (right, left)
    if allow_containment and min(len(lwords), len(rwords)) >= 8 and f" {short} " in f" {long} ":
        return "contained-prompt"
    if min(len(lwords), len(rwords)) < MIN_NEAR_TOKENS:
        return None
    lhs, rhs = features(left), features(right)
    common = len(lhs & rhs)
    if common >= .80 * (len(lhs) + len(rhs) - common):
        return "trigram-jaccard"
    if allow_containment and min(len(lhs), len(rhs)) >= 15 and common >= .95 * min(len(lhs), len(rhs)):
        return "trigram-containment"
    return None


class EvaluationIndex:
    """A fixed benchmark index. The training stream never enlarges this object."""
    def __init__(self):
        self.records = {}
        self.postings = defaultdict(list)

    def add(self, text, witness):
        value = normalized(text)
        if not value:
            raise ValueError(f"Empty evaluation text: {witness}")
        if value in self.records:
            return
        self.records[value] = witness
        words = value.split()
        # Prefix anchors retrieve every complete benchmark embedded in a longer passage.
        prefix = " ".join(words[:12])
        for key in sorted(set([prefix, *anchors(words)])):
            self.postings[f" {key} "].append(value)

    def build(self):
        import ahocorasick
        self.matcher = ahocorasick.Automaton()
        for key, values in self.postings.items():
            self.matcher.add_word(key, values)
        if not self.postings:
            raise ValueError("The evaluation index is empty.")
        self.matcher.make_automaton()
        self.postings.clear()

    def match(self, value):
        witness = self.records.get(value)
        if witness is not None:
            return f"normalized-exact:{witness}"
        candidates = set()
        for _, matches in self.matcher.iter(" " + value + " "):
            for other in matches:
                if other in candidates:
                    continue
                candidates.add(other)
                method = similarity(value, other, True)
                if method:
                    return f"{method}:{self.records[other]}"
        return None


class Groups:
    def __init__(self, db):
        self.db = db
        db.executescript("""
            CREATE TABLE components (id INTEGER PRIMARY KEY, parent INTEGER NOT NULL);
            CREATE TABLE aliases (key TEXT PRIMARY KEY, member INTEGER NOT NULL) WITHOUT ROWID;
            CREATE TABLE prompts (id INTEGER PRIMARY KEY, norm TEXT UNIQUE, member INTEGER NOT NULL);
            CREATE TABLE buckets (key TEXT, prompt INTEGER, PRIMARY KEY(key,prompt)) WITHOUT ROWID;
        """)
        self.saturated = set()
        self.near_edges = 0

    def root(self, member):
        path = []
        while True:
            parent = self.db.execute("SELECT parent FROM components WHERE id=?", (member,)).fetchone()[0]
            if parent == member:
                break
            path.append(member)
            member = parent
        for old in path[:-1]:
            self.db.execute("UPDATE components SET parent=? WHERE id=?", (member, old))
        return member

    def join(self, left, right):
        left, right = self.root(left), self.root(right)
        if left != right:
            self.db.execute("UPDATE components SET parent=? WHERE id=?", (min(left, right), max(left, right)))

    def alias(self, member, key):
        row = self.db.execute("SELECT member FROM aliases WHERE key=?", (key,)).fetchone()
        if row:
            self.join(member, row[0])
        else:
            self.db.execute("INSERT INTO aliases VALUES(?,?)", (key, member))

    def add(self, member):
        self.db.execute("INSERT INTO components VALUES(?,?)", (member, member))

    def prompt(self, member, value):
        db = self.db
        old = db.execute("SELECT member FROM prompts WHERE norm=?", (value,)).fetchone()
        if old:
            self.join(member, old[0])
            return
        pid = db.execute("INSERT INTO prompts(norm,member) VALUES(?,?)", (value, member)).lastrowid
        candidates = set()
        for key in anchors(value.split()):
            # Highly recurrent lexical templates cannot bound a candidate search.
            key = digest(key)[:24]
            if key in self.saturated:
                continue
            hits = db.execute("SELECT prompt FROM buckets WHERE key=? LIMIT ?", (key, MAX_BUCKET))
            hits = [r[0] for r in hits]
            if len(hits) == MAX_BUCKET:
                self.saturated.add(key)
                continue
            candidates.update(hits)
            db.execute("INSERT INTO buckets VALUES(?,?)", (key, pid))
        for hit in sorted(candidates):
            other, other_member = db.execute("SELECT norm,member FROM prompts WHERE id=?", (hit,)).fetchone()
            if similarity(value, other, False):
                self.join(member, other_member)
                self.near_edges += 1
