"""Run unseen held-out test confirmation (GSM8K test + HumanEval + MT-Bench) on Colab.

Reuses Team 34's exact controlled decoder (CacheQwen), fixed-tile BF16 matmul,
fused attention-cache writes, Triton best-first tree search, and pinned
Qwen/Qwen3-8B + tencent/Qwen3-8B-DSpine-b16 weights.

Default arms match the 2x2 depth x branching Shapley factorial in Golem-Compact.tex:
    target/serial                                     (AR)
    dspine/graph-15                                   (C_15)
    dspine/graph-31                                   (C_31)
    dspine/graph-tree-best31-flex-shared              (T_15)
    dspine/graph-tree-best31-d31-first31-flex-shared  (T_31)

Subcommands:
    prepare-assets  Download and SHA-256 verify Qwen3-8B, DSpine, and pinned sources
    run             Qualify kernels/graphs and run 2-repeat interleaved evaluation
    score           Recompute CSV summaries, Shapley shares, and CIs from JSONL files
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from decimal import Decimal
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import subprocess
import sys
import time
import unicodedata
import urllib.request

TARGET_REPO = "Qwen/Qwen3-8B"
TARGET_REV = "b968826d9c46dd6066d109eabc6255188de91218"
DSPINE_KEY = "dspine"
PROTOCOL = "heldout-colab-a100-v2"
CAP = 2048
MIN_CAPACITY = 3072  # divisible by 64; comfortably fits prompts + 2048 + 32

GSM8K_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/"
    "3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl"
)
GSM8K_SHA256 = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"

HUMANEVAL_URL = (
    "https://raw.githubusercontent.com/openai/human-eval/"
    "b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz"
)
HUMANEVAL_SHA256 = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"

MTBENCH_URL = (
    "https://raw.githubusercontent.com/SafeAILab/EAGLE/"
    "cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/data/mt_bench/question.jsonl"
)
MTBENCH_SHA256 = "119565adbab82227089cefdb44c8d7e2cf04dc0a0ec233634c82e7d4e2a944f7"

GSM8K_SUFFIX = "\n\nShow your reasoning. Put your final answer inside \\boxed{}."
HUMANEVAL_PREFIX = (
    "Continue the Python code below. Return only the missing code, with its original indentation.\n\n"
)

PRIOR_GSM8K = {f"gsm8k/test/{i}" for i in range(8)}
PRIOR_HUMANEVAL = {f"HumanEval/{i}" for i in range(8)}
# From benchmarks/sources/chat-and-news/chat-manifest.json (pilot + historical exclusions).
PRIOR_MTBENCH = {
    "mt-bench/81", "mt-bench/82", "mt-bench/83", "mt-bench/84",
    "mt-bench/91", "mt-bench/101", "mt-bench/111", "mt-bench/121",
    "mt-bench/131", "mt-bench/141", "mt-bench/151",
}
MTBENCH_CATEGORIES = (
    "coding", "extraction", "humanities", "math",
    "reasoning", "roleplay", "stem", "writing",
)

ARMS = (
    ("target", "serial"),
    ("dspine", "graph-15"),
    ("dspine", "graph-31"),
    ("dspine", "graph-tree-best31-flex-shared"),
    ("dspine", "graph-tree-best31-d31-first31-flex-shared"),
)
ARM_DEPTH = {
    "target/serial": 0,
    "dspine/graph-15": 15,
    "dspine/graph-31": 31,
    "dspine/graph-tree-best31-flex-shared": 15,
    "dspine/graph-tree-best31-d31-first31-flex-shared": 31,
}
ARM_COMPUTED_WIDTH = {
    "dspine/graph-15": 15,
    "dspine/graph-31": 31,
    "dspine/graph-tree-best31-flex-shared": 15,
    "dspine/graph-tree-best31-d31-first31-flex-shared": 31,
}

C15 = "dspine/graph-15"
C31 = "dspine/graph-31"
T15 = "dspine/graph-tree-best31-flex-shared"
T31 = "dspine/graph-tree-best31-d31-first31-flex-shared"

PRIMARY_COMPARISONS = (
    (C15, "target/serial"),
    (C31, "target/serial"),
    (T15, "target/serial"),
    (T31, "target/serial"),
    (C31, C15),
    (T15, C15),
    (T31, C31),
    (T31, T15),
    (T31, C15),
)

WARM_PROMPTS = (
    "Write the integers from one through twenty in ascending order.",
    "Write a Python function that returns the sum of the squares of a list of integers.",
)


# ---------------------------------------------------------------------------
# Pure-stdlib utilities (identical semantics to math_panel.py / artifacts.py)
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_digest(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def normalize_text(s: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def word_spans(text: str, width: int = 12):
    words = re.findall(r"[^\W_]+", text)
    for i in range(len(words) - width + 1):
        yield tuple(words[i : i + width])


class OverlapMatcher:
    """Flag exact normalized match or any 12-word consecutive span overlap."""

    def __init__(self, candidates: dict[str, str]):
        self.full = {normalize_text(v): k for k, v in candidates.items()}
        short = [s for s in self.full if len(re.findall(r"[^\W_]+", s)) < 14]
        self.pattern = re.compile("|".join(map(re.escape, short))) if short else None
        self.lookup: dict[tuple[str, ...], set[str]] = {}
        for text, key in self.full.items():
            for sp in word_spans(text):
                self.lookup.setdefault(sp, set()).add(key)

    def match(self, text: str) -> set[str]:
        norm = normalize_text(text)
        found: set[str] = set()
        if self.pattern:
            for m in self.pattern.finditer(norm):
                found.add(self.full[m.group(0)])
        for sp in word_spans(norm):
            if sp in self.lookup:
                found.update(self.lookup[sp])
        return found


def parse_number(s: str) -> Decimal | None:
    value = s.strip()
    if not re.fullmatch(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?", value):
        return None
    return Decimal(value.replace(",", ""))


def score_gsm8k(text: str, reference: str, stopped: bool) -> str:
    if parse_number(reference) is None:
        raise ValueError(f"Invalid GSM8K reference number: {reference!r}")
    if not stopped:
        return "capped"
    chunks = re.split(r"\\boxed\s*", text)
    if len(chunks) < 2:
        return "no_box"
    m = re.match(r"\{([^{}]*)\}", chunks[-1])
    value = parse_number(m.group(1)) if m else None
    if value is None:
        return "invalid_box"
    return "correct" if value == parse_number(reference) else "wrong"


def strip_code_fences(text: str) -> str:
    """Secondary diagnostic helper: extract body from markdown python fences if present."""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1)
    m_open = re.match(r"^\s*```(?:python|py)?\s*\n(.*)$", text, flags=re.DOTALL | re.IGNORECASE)
    if m_open:
        return m_open.group(1)
    return text


_HE_HARNESS = r"""
import sys, json, random
payload = json.loads(sys.stdin.read())
random.seed(42)
ns = {"__name__": "__candidate__"}
try:
    exec(compile(payload["code"], "candidate.py", "exec"), ns)
    exec(compile(payload["test"], "tests.py", "exec"), ns)
    ns["check"](ns[payload["entry_point"]])
except (SyntaxError, IndentationError):
    print("__HPML_STATUS__:syntax")
except AssertionError:
    print("__HPML_STATUS__:fail")
except BaseException:
    print("__HPML_STATUS__:runtime")
else:
    print("__HPML_STATUS__:pass")
"""


def grade_humaneval_subprocess(
    prompt_code: str,
    completion_text: str,
    test_code: str,
    entry_point: str,
    stopped: bool,
    timeout_s: float = 10.0,
) -> str:
    """Execute prompt_code + completion_text against official check() in an isolated subprocess."""
    if not stopped:
        return "capped"
    if not entry_point.isidentifier():
        raise ValueError(f"Invalid entry_point: {entry_point!r}")
    payload = json.dumps(
        {
            "code": prompt_code + completion_text,
            "test": test_code,
            "entry_point": entry_point,
        }
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _HE_HARNESS],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "code_timeout"
    status = None
    for line in proc.stdout.splitlines():
        if line.startswith("__HPML_STATUS__:"):
            status = line.split(":", 1)[1].strip()
    if status == "pass":
        return "correct"
    if status in {"syntax", "fail", "runtime"}:
        return f"code_{status}"
    return "code_runtime"


def verify_humaneval_grader(items: list[EvalItem], timeout_s: float = 10.0) -> dict:
    """Verify all canonical solutions pass and a deliberate failing assertion fails."""
    passed = 0
    failures = []
    for item in items:
        res = grade_humaneval_subprocess(
            item.bare_text, item.canonical_solution, item.test_code, item.entry_point, True, timeout_s
        )
        if res == "correct":
            passed += 1
        else:
            failures.append((item.id, res))
    bad = grade_humaneval_subprocess(
        items[0].bare_text,
        items[0].canonical_solution,
        "def check(candidate):\n    assert False\n",
        items[0].entry_point,
        True,
        timeout_s,
    )
    if failures or bad != "code_fail":
        raise RuntimeError(
            f"HumanEval grader control failed: {passed}/{len(items)} passed, "
            f"failures={failures}, negative_control={bad}"
        )
    return {"canonical_passed": passed, "canonical_total": len(items), "negative_control": bad}


@dataclass(frozen=True)
class EvalItem:
    index: int
    id: str
    task: str
    stratum: str
    bare_text: str
    message: str
    gold: str = ""
    test_code: str = ""
    entry_point: str = ""
    canonical_solution: str = ""


def download_verified(url: str, dest: Path, expected_sha256: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and sha256_file(dest) == expected_sha256:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    actual = sha256_file(tmp)
    if actual != expected_sha256:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual}")
    os.replace(tmp, dest)
    return dest


def load_dev_texts(repo_root: Path) -> list[str]:
    texts: list[str] = []
    dev32 = repo_root / "training" / "released_dev32.json"
    if dev32.exists():
        for row in json.loads(dev32.read_text())["rows"]:
            for m in row["messages"]:
                texts.append(m["content"])
    trial = repo_root / "benchmarks" / "inputs" / "trial-first-three.jsonl"
    if trial.exists():
        for line in trial.read_text().splitlines():
            if not line.strip():
                continue
            for m in json.loads(line)["messages"]:
                texts.append(m["content"])
    return texts


def _dedup_and_screen(
    rows: list[dict],
    *,
    id_fn,
    bare_fn,
    blocked_ids: set[str],
    dev_texts: list[str],
) -> tuple[list[dict], int, int]:
    blocked_count = len([r for r in rows if id_fn(r) in blocked_ids])
    eligible_raw = [r for r in rows if id_fn(r) not in blocked_ids]
    candidates: dict[str, str] = {}
    seen_norms: set[str] = set()
    unique_rows = []
    for r in eligible_raw:
        rid = id_fn(r)
        bare = bare_fn(r)
        norm = normalize_text(bare)
        if not norm or norm in seen_norms:
            continue
        seen_norms.add(norm)
        candidates[rid] = bare
        unique_rows.append(r)

    matcher = OverlapMatcher(candidates)
    overlap_ids: set[str] = set()
    for t in dev_texts:
        overlap_ids.update(matcher.match(t))
    clean = [r for r in unique_rows if id_fn(r) not in overlap_ids]
    return clean, blocked_count, len(overlap_ids)


def select_stratified(
    rows: list[dict],
    *,
    task: str,
    id_fn,
    bare_fn,
    blocked_ids: set[str],
    dev_texts: list[str],
    total: int,
) -> tuple[list[dict], dict]:
    """Exclude prior IDs and dev overlaps, then sample total//4 per char-length quartile."""
    if total % 4 != 0 or total < 4:
        raise ValueError("total must be a positive multiple of 4")
    per_q = total // 4
    clean, blocked_count, overlap_count = _dedup_and_screen(
        rows, id_fn=id_fn, bare_fn=bare_fn, blocked_ids=blocked_ids, dev_texts=dev_texts
    )

    clean.sort(key=lambda r: (len(bare_fn(r)), id_fn(r)))
    n = len(clean)
    quartiles: list[list[dict]] = []
    for q in range(4):
        bucket = clean[q * n // 4 : (q + 1) * n // 4]
        if len(bucket) < per_q:
            raise ValueError(f"{task} quartile {q} has only {len(bucket)} items, need {per_q}")
        bucket_sorted = sorted(
            bucket,
            key=lambda r: (
                hashlib.sha256(f"{PROTOCOL}/{task}/{id_fn(r)}".encode()).hexdigest(),
                id_fn(r),
            ),
        )
        quartiles.append(bucket_sorted[:per_q])

    chosen = []
    for j in range(per_q):
        for q in range(4):
            row = dict(quartiles[q][j])
            row["_stratum"] = f"q{q}"
            chosen.append(row)

    stats = {
        "source_total": len(rows),
        "blocked_prior_ids": blocked_count,
        "excluded_dev_overlap": overlap_count,
        "eligible_after_exclusions": len(clean),
        "selected": len(chosen),
        "per_stratum": per_q,
    }
    return chosen, stats


def select_mtbench(
    rows: list[dict],
    *,
    dev_texts: list[str],
    total: int = 48,
) -> tuple[list[dict], dict]:
    """Exclude pilot/historical IDs and dev overlaps, then sample across all 8 MT-Bench categories."""
    if total == 0:
        return [], {"source_total": len(rows), "selected": 0}
    if total > 69:
        raise ValueError("Cannot select more than available unseen MT-Bench prompts")
    clean, blocked_count, overlap_count = _dedup_and_screen(
        rows,
        id_fn=lambda r: r["_id"],
        bare_fn=lambda r: r["turns"][0],
        blocked_ids=PRIOR_MTBENCH,
        dev_texts=dev_texts,
    )
    if len(clean) < total:
        raise ValueError(f"Only {len(clean)} clean MT-Bench prompts available, need {total}")

    by_cat: dict[str, list[dict]] = {c: [] for c in MTBENCH_CATEGORIES}
    for r in clean:
        cat = r["category"]
        if cat not in by_cat:
            raise ValueError(f"Unexpected MT-Bench category: {cat}")
        by_cat[cat].append(r)

    def sort_key(r: dict):
        return (hashlib.sha256(f"{PROTOCOL}/mt-bench/{r['_id']}".encode()).hexdigest(), r["_id"])

    strata = [sorted(by_cat[c], key=sort_key) for c in MTBENCH_CATEGORIES]
    base_quota = total // len(MTBENCH_CATEGORIES)
    counts = [min(base_quota, len(s)) for s in strata]
    while sum(counts) < total:
        avail = [i for i, s in enumerate(strata) if counts[i] < len(s)]
        if not avail:
            raise ValueError("Exhausted MT-Bench categories")
        j = min(avail, key=lambda i: (counts[i], sort_key(strata[i][counts[i]]), i))
        counts[j] += 1

    chosen = []
    for j in range(max(counts)):
        for i, (s, cnt) in enumerate(zip(strata, counts)):
            if j < cnt:
                row = dict(s[j])
                row["_stratum"] = MTBENCH_CATEGORIES[i]
                chosen.append(row)

    stats = {
        "source_total": len(rows),
        "blocked_prior_ids": blocked_count,
        "excluded_dev_overlap": overlap_count,
        "eligible_after_exclusions": len(clean),
        "selected": len(chosen),
        "counts_by_category": {
            cat: cnt for cat, cnt in zip(MTBENCH_CATEGORIES, counts)
        },
    }
    return chosen, stats


def build_unseen_items(
    repo_root: Path,
    data_dir: Path,
    *,
    n_gsm8k: int = 96,
    n_humaneval: int = 48,
    n_mtbench: int = 48,
) -> tuple[list[EvalItem], list[EvalItem], list[EvalItem], dict]:
    dev_texts = load_dev_texts(repo_root)
    meta: dict = {"protocol": PROTOCOL}

    gsm_items: list[EvalItem] = []
    if n_gsm8k > 0:
        gsm_path = download_verified(GSM8K_URL, data_dir / "gsm8k_test.jsonl", GSM8K_SHA256)
        gsm_rows = []
        for idx, line in enumerate(gsm_path.read_text().splitlines()):
            if line.strip():
                obj = json.loads(line)
                obj["_id"] = f"gsm8k/test/{idx}"
                gsm_rows.append(obj)
        gsm_sel, gsm_stats = select_stratified(
            gsm_rows,
            task="gsm8k",
            id_fn=lambda r: r["_id"],
            bare_fn=lambda r: r["question"],
            blocked_ids=PRIOR_GSM8K,
            dev_texts=dev_texts,
            total=n_gsm8k,
        )
        for i, r in enumerate(gsm_sel):
            _, sep, gold = r["answer"].rpartition("#### ")
            if not sep or parse_number(gold) is None:
                raise ValueError(f"Missing numeric gold for {r['_id']}")
            gsm_items.append(
                EvalItem(
                    index=i,
                    id=r["_id"],
                    task="gsm8k",
                    stratum=r["_stratum"],
                    bare_text=r["question"],
                    message=r["question"] + GSM8K_SUFFIX,
                    gold=gold.strip(),
                )
            )
        meta["gsm8k"] = {
            **gsm_stats,
            "sha256": GSM8K_SHA256,
            "selected_ids": [x.id for x in gsm_items],
            "panel_digest": json_digest([x.id for x in gsm_items]),
        }

    he_items: list[EvalItem] = []
    if n_humaneval > 0:
        he_path = download_verified(HUMANEVAL_URL, data_dir / "HumanEval.jsonl.gz", HUMANEVAL_SHA256)
        he_rows = []
        with gzip.open(he_path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    he_rows.append(json.loads(line))
        he_sel, he_stats = select_stratified(
            he_rows,
            task="humaneval",
            id_fn=lambda r: r["task_id"],
            bare_fn=lambda r: r["prompt"],
            blocked_ids=PRIOR_HUMANEVAL,
            dev_texts=dev_texts,
            total=n_humaneval,
        )
        for i, r in enumerate(he_sel):
            he_items.append(
                EvalItem(
                    index=i,
                    id=r["task_id"],
                    task="humaneval",
                    stratum=r["_stratum"],
                    bare_text=r["prompt"],
                    message=HUMANEVAL_PREFIX + r["prompt"],
                    test_code=r["test"],
                    entry_point=r["entry_point"],
                    canonical_solution=r["canonical_solution"],
                )
            )
        meta["humaneval"] = {
            **he_stats,
            "sha256": HUMANEVAL_SHA256,
            "selected_ids": [x.id for x in he_items],
            "panel_digest": json_digest([x.id for x in he_items]),
        }

    mt_items: list[EvalItem] = []
    if n_mtbench > 0:
        mt_path = download_verified(MTBENCH_URL, data_dir / "mt_bench.jsonl", MTBENCH_SHA256)
        mt_rows = []
        for line in mt_path.read_text().splitlines():
            if line.strip():
                obj = json.loads(line)
                obj["_id"] = f"mt-bench/{obj['question_id']}"
                mt_rows.append(obj)
        mt_sel, mt_stats = select_mtbench(mt_rows, dev_texts=dev_texts, total=n_mtbench)
        for i, r in enumerate(mt_sel):
            turn1 = r["turns"][0]
            mt_items.append(
                EvalItem(
                    index=i,
                    id=r["_id"],
                    task="mt-bench",
                    stratum=r["_stratum"],
                    bare_text=turn1,
                    message=turn1,
                )
            )
        meta["mt-bench"] = {
            **mt_stats,
            "sha256": MTBENCH_SHA256,
            "selected_ids": [x.id for x in mt_items],
            "panel_digest": json_digest([x.id for x in mt_items]),
        }

    return gsm_items, he_items, mt_items, meta


# ---------------------------------------------------------------------------
# Pure-stdlib statistics, bootstrap CIs, Shapley decomposition, and CSV export
# ---------------------------------------------------------------------------

def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


def export_csv(rows: list[dict]) -> str:
    if not rows:
        return ""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {k: format(v, ".9g") if isinstance(v, float) else v for k, v in row.items()}
        )
    return buf.getvalue()


def stratified_bootstrap_ci(
    strata: list[str],
    cand_sec: list[float],
    ref_sec: list[float],
    cand_ok: list[int] | None = None,
    ref_ok: list[int] | None = None,
    *,
    trials: int = 10000,
    seed: int = 20261212,
) -> dict:
    """Stratified paired bootstrap resampling whole prompts within each stratum."""
    by_s: dict[str, list[int]] = {}
    for i, s in enumerate(strata):
        by_s.setdefault(s, []).append(i)
    keys = sorted(by_s.keys())
    rng = random.Random(seed)

    sum_c = sum(cand_sec)
    sum_r = sum(ref_sec)
    point_saved_pct = 100.0 * (1.0 - sum_c / sum_r) if sum_r > 0 else float("nan")
    point_speedup = sum_r / sum_c if sum_c > 0 else float("nan")

    use_acc = cand_ok is not None and ref_ok is not None and sum(cand_ok) > 0 and sum(ref_ok) > 0
    point_cost_saved = (
        100.0 * (1.0 - (sum_c * sum(ref_ok)) / (sum_r * sum(cand_ok)))
        if (use_acc and sum_r > 0)
        else None
    )

    saved_draws: list[float] = []
    speedup_draws: list[float] = []
    cost_saved_draws: list[float] = []

    for _ in range(trials):
        tc = tr = 0.0
        okc = okr = 0
        for sk in keys:
            bucket = by_s[sk]
            k = len(bucket)
            for _ in range(k):
                idx = bucket[rng.randrange(k)]
                tc += cand_sec[idx]
                tr += ref_sec[idx]
                if use_acc:
                    okc += cand_ok[idx]
                    okr += ref_ok[idx]
        if tr > 0:
            saved_draws.append(100.0 * (1.0 - tc / tr))
        if tc > 0:
            speedup_draws.append(tr / tc)
        if use_acc and tr > 0 and okc > 0 and okr > 0:
            cost_saved_draws.append(100.0 * (1.0 - (tc * okr) / (tr * okc)))

    return {
        "saved_pct": point_saved_pct,
        "saved_low_pct": percentile(saved_draws, 0.025),
        "saved_high_pct": percentile(saved_draws, 0.975),
        "speedup": point_speedup,
        "speedup_low": percentile(speedup_draws, 0.025),
        "speedup_high": percentile(speedup_draws, 0.975),
        "saved_per_correct_pct": point_cost_saved if point_cost_saved is not None else "",
        "saved_per_correct_low_pct": (
            percentile(cost_saved_draws, 0.025) if (use_acc and len(cost_saved_draws) == trials) else ""
        ),
        "saved_per_correct_high_pct": (
            percentile(cost_saved_draws, 0.975) if (use_acc and len(cost_saved_draws) == trials) else ""
        ),
        "resamples": trials,
        "defined_cost_resamples": len(cost_saved_draws) if use_acc else 0,
    }


def shapley_decomposition(
    strata: list[str],
    c15: list[float],
    c31: list[float],
    t15: list[float],
    t31: list[float],
    *,
    trials: int = 10000,
    seed: int = 20261212,
) -> dict:
    """Two-factor Shapley split of Delta = C15 - T31 into depth D and branching B."""
    if not (len(strata) == len(c15) == len(c31) == len(t15) == len(t31)):
        raise ValueError("Mismatched Shapley input lengths")
    d_vec = [0.5 * ((a - b) + (c - d)) for a, b, c, d in zip(c15, c31, t15, t31)]
    b_vec = [0.5 * ((a - c) + (b - d)) for a, b, c, d in zip(c15, c31, t15, t31)]
    tot_c15, tot_c31, tot_t15, tot_t31 = sum(c15), sum(c31), sum(t15), sum(t31)
    d_sum = sum(d_vec)
    b_sum = sum(b_vec)
    delta = tot_c15 - tot_t31
    depth_share = 100.0 * d_sum / delta if delta > 0 else ""
    branch_share = 100.0 * b_sum / delta if delta > 0 else ""

    by_s: dict[str, list[int]] = {}
    for i, s in enumerate(strata):
        by_s.setdefault(s, []).append(i)
    keys = sorted(by_s.keys())
    rng = random.Random(seed)
    d_shares: list[float] = []
    b_shares: list[float] = []
    for _ in range(trials):
        ds = bs = 0.0
        for sk in keys:
            bucket = by_s[sk]
            k = len(bucket)
            for _ in range(k):
                idx = bucket[rng.randrange(k)]
                ds += d_vec[idx]
                bs += b_vec[idx]
        tot = ds + bs
        if tot > 0:
            d_shares.append(100.0 * ds / tot)
            b_shares.append(100.0 * bs / tot)

    return {
        "prompts": len(strata),
        "c15_seconds": tot_c15,
        "c31_seconds": tot_c31,
        "t15_seconds": tot_t15,
        "t31_seconds": tot_t31,
        "delta_seconds": delta,
        "depth_seconds": d_sum,
        "branch_seconds": b_sum,
        "depth_share_pct": depth_share,
        "depth_share_low_pct": percentile(d_shares, 0.025) if len(d_shares) == trials else "",
        "depth_share_high_pct": percentile(d_shares, 0.975) if len(d_shares) == trials else "",
        "branch_share_pct": branch_share,
        "branch_share_low_pct": percentile(b_shares, 0.025) if len(b_shares) == trials else "",
        "branch_share_high_pct": percentile(b_shares, 0.975) if len(b_shares) == trials else "",
        "depth_gt_branch_prompts": sum(1 for dv, bv in zip(d_vec, b_vec) if dv > bv),
        "branch_gt_depth_prompts": sum(1 for dv, bv in zip(d_vec, b_vec) if bv > dv),
    }


def _task_csv_name(task_name: str, count: int) -> str:
    prefix = "mtbench" if task_name == "mt-bench" else task_name
    return f"{prefix}-{count}-a100.csv"


def summarize_and_export(
    out_dir: Path,
    gsm8k_items: list[EvalItem],
    he_items: list[EvalItem],
    mt_items: list[EvalItem],
    tokenizer,
    eos: list[int],
    receipt: dict,
    *,
    timeout_s: float = 10.0,
) -> tuple[list[dict], list[dict], list[dict]]:
    totals_rows: list[dict] = []
    comp_rows: list[dict] = []
    shapley_rows: list[dict] = []
    eos_set = set(eos)
    arm_names = [f"{k}/{p}" for k, p in ARMS]

    for task_name, items in (("gsm8k", gsm8k_items), ("humaneval", he_items), ("mt-bench", mt_items)):
        if not items:
            continue
        timing_path = out_dir / f"{task_name}_timing.jsonl"
        if not timing_path.exists():
            continue
        raw_rows = [
            json.loads(line) for line in timing_path.read_text().splitlines() if line.strip()
        ]
        by_key = {(r["method"], r["repeat"], r["index"]): r for r in raw_rows}
        grade_cache: dict[tuple[int, tuple[int, ...]], tuple[str, str]] = {}
        per_req_rows: list[dict] = []
        item_map = {it.index: it for it in items}

        for r in sorted(raw_rows, key=lambda x: (x["index"], x["repeat"], x["order"])):
            it = item_map[r["index"]]
            ids = r["ids"]
            stopped = bool(ids and ids[-1] in eos_set)
            ckey = (it.index, tuple(ids))
            if ckey not in grade_cache:
                if task_name == "mt-bench":
                    g = "unjudged" if stopped else "capped"
                    g_ext = g
                else:
                    text = tokenizer.decode(
                        ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
                    )
                    if task_name == "gsm8k":
                        g = score_gsm8k(text, it.gold, stopped)
                        g_ext = g
                    else:
                        g = grade_humaneval_subprocess(
                            it.bare_text, text, it.test_code, it.entry_point, stopped, timeout_s
                        )
                        stripped = strip_code_fences(text)
                        g_ext = g if stripped == text else grade_humaneval_subprocess(
                            it.bare_text, stripped, it.test_code, it.entry_point, stopped, timeout_s
                        )
                grade_cache[ckey] = (g, g_ext)
            g, g_ext = grade_cache[ckey]
            ref_row = by_key[("target/serial", r["repeat"], r["index"])]
            exact = int(ids == ref_row["ids"])
            per_req_rows.append(
                {
                    "task": task_name,
                    "prompt_id": it.id,
                    "index": it.index,
                    "stratum": it.stratum,
                    "repeat": r["repeat"],
                    "method": r["method"],
                    "order": r["order"],
                    "prompt_tokens": r["prompt_tokens"],
                    "output_tokens": len(ids),
                    "seconds": r["seconds"],
                    "stopped": int(stopped),
                    "grade": g,
                    "grade_extracted": g_ext,
                    "exact": exact,
                    "verifier_steps": r["rounds"],
                    "accepted": r["accepted"],
                    "trace": r.get("trace", ""),
                }
            )

        (out_dir / _task_csv_name(task_name, len(items))).write_text(export_csv(per_req_rows))

        serial_rows = [r for r in per_req_rows if r["method"] == "target/serial"]
        serial_sec_total = sum(r["seconds"] for r in serial_rows)
        per_prompt_data: dict[str, tuple[list[str], list[float], list[int]]] = {}

        for mname in arm_names:
            mr = [r for r in per_req_rows if r["method"] == mname]
            if not mr:
                continue
            tot_sec = sum(r["seconds"] for r in mr)
            tot_tok = sum(r["output_tokens"] for r in mr)
            tot_steps = sum(r["verifier_steps"] for r in mr)
            tot_acc = sum(r["accepted"] for r in mr)
            n_ok = sum(1 for r in mr if r["grade"] == "correct")
            n_ok_ext = sum(1 for r in mr if r["grade_extracted"] == "correct")
            n_exact = sum(r["exact"] for r in mr)
            n_stopped = sum(r["stopped"] for r in mr)
            lats = [r["seconds"] for r in mr]
            tps = tot_tok / tot_sec if tot_sec > 0 else float("nan")
            tau = (tot_tok - len(mr)) / tot_steps if tot_steps > 0 else float("nan")
            totals_rows.append(
                {
                    "task": task_name,
                    "method": mname,
                    "attempts": len(mr),
                    "exact": n_exact,
                    "stopped": n_stopped,
                    "correct": n_ok if task_name != "mt-bench" else "",
                    "correct_extracted": n_ok_ext if task_name != "mt-bench" else "",
                    "output_tokens": tot_tok,
                    "seconds": tot_sec,
                    "tokens_s": tps,
                    "speedup_vs_serial": serial_sec_total / tot_sec if tot_sec > 0 else float("nan"),
                    "gpu_s_per_1k_tokens": 1000.0 / tps if tps > 0 else float("nan"),
                    "gpu_s_per_correct": (tot_sec / n_ok) if (task_name != "mt-bench" and n_ok > 0) else "",
                    "latency_p50_s": percentile(lats, 0.50),
                    "latency_p95_s": percentile(lats, 0.95),
                    "verifier_steps": tot_steps,
                    "accepted": tot_acc,
                    "tau_out": tau,
                }
            )
            ss, secs, oks = [], [], []
            for it in items:
                ir = [r for r in mr if r["index"] == it.index]
                ss.append(it.stratum)
                secs.append(sum(r["seconds"] for r in ir))
                oks.append(sum(1 for r in ir if r["grade"] == "correct"))
            per_prompt_data[mname] = (ss, secs, oks)

        seed = 20261212 if task_name == "gsm8k" else 20261213
        for cand, ref in PRIMARY_COMPARISONS:
            if cand not in per_prompt_data or ref not in per_prompt_data:
                continue
            ss, c_sec, c_ok = per_prompt_data[cand]
            _, r_sec, r_ok = per_prompt_data[ref]
            ci = stratified_bootstrap_ci(
                ss,
                c_sec,
                r_sec,
                c_ok if task_name != "mt-bench" else None,
                r_ok if task_name != "mt-bench" else None,
                trials=10000,
                seed=seed,
            )
            c_steps = sum(r["verifier_steps"] for r in per_req_rows if r["method"] == cand)
            r_steps = sum(r["verifier_steps"] for r in per_req_rows if r["method"] == ref)
            prompt_wins = sum(1 for cs, rs in zip(c_sec, r_sec) if cs < rs)
            comp_rows.append(
                {
                    "task": task_name,
                    "method": cand,
                    "reference": ref,
                    "prompts": len(items),
                    "prompt_wins": prompt_wins,
                    "calls": c_steps,
                    "reference_calls": r_steps,
                    "calls_saved_pct": 100.0 * (1.0 - c_steps / r_steps) if r_steps > 0 else "",
                    **ci,
                }
            )

        if all(k in per_prompt_data for k in (C15, C31, T15, T31)):
            sh = shapley_decomposition(
                per_prompt_data[C15][0],
                per_prompt_data[C15][1],
                per_prompt_data[C31][1],
                per_prompt_data[T15][1],
                per_prompt_data[T31][1],
                trials=10000,
                seed=seed,
            )
            shapley_rows.append({"task": task_name, **sh})

    (out_dir / "totals.csv").write_text(export_csv(totals_rows))
    (out_dir / "comparisons.csv").write_text(export_csv(comp_rows))
    (out_dir / "shapley.csv").write_text(export_csv(shapley_rows))
    write_json(out_dir / "receipt.json", receipt)
    return totals_rows, comp_rows, shapley_rows


# ---------------------------------------------------------------------------
# GPU / Hugging Face asset preparation and controlled execution
# ---------------------------------------------------------------------------

def prepare_colab_root(root: Path) -> None:
    from huggingface_hub import snapshot_download
    from ..acquire_released import acquire_source, load_catalog, write_record
    from . import peers

    root.mkdir(parents=True, exist_ok=True)
    for src_key in ("deepspec", "dflash"):
        src_dir = root / "sources" / src_key
        src_dir.parent.mkdir(parents=True, exist_ok=True)
        spec = load_catalog()["sources"][src_key]
        print(f"Fetching pinned {spec['github']} source -> {src_dir}", flush=True)
        acquire_source(src_dir, spec, download=True)

    peer_ws = root / "research-reuse-dec12" / "peers"
    peer_ws.mkdir(parents=True, exist_ok=True)
    print(f"Fetching pinned Tencent/DSpine source -> {peer_ws / 'dspine'}", flush=True)
    acquire_source(peer_ws / "dspine", peers.catalog()["sources"]["dspine"], download=True)

    d_entry = peers.catalog()["models"]["dspine"]
    print(f"Downloading {d_entry['id']} @ {d_entry['revision']}", flush=True)
    d_snap = Path(
        snapshot_download(
            d_entry["id"],
            revision=d_entry["revision"],
            allow_patterns=list(d_entry["files"]),
            max_workers=2,
        )
    )
    d_checks = peers.verify("dspine", d_snap)
    write_record(peer_ws / "dspine.json", d_checks)
    print("Verified DSpine:", d_checks["sha256"], flush=True)

    print(f"Downloading {TARGET_REPO} @ {TARGET_REV}", flush=True)
    q_snap = Path(
        snapshot_download(
            TARGET_REPO,
            revision=TARGET_REV,
            allow_patterns=[
                "config.json",
                "generation_config.json",
                "model.safetensors.index.json",
                "*.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.json",
                "merges.txt",
            ],
            max_workers=4,
        )
    )
    index = json.loads((q_snap / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    required = shards | {
        "config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
    }
    verified_sha = {}
    for name in sorted(required):
        p = q_snap / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing Qwen file: {p}")
        verified_sha[name] = sha256_file(p)
        print(f"  Verified {name}: {verified_sha[name][:16]}...", flush=True)
    write_record(
        root / "teacher-snapshot.json",
        {
            "model_id": TARGET_REPO,
            "revision": TARGET_REV,
            "path": str(q_snap),
            "verified_sha256": verified_sha,
        },
    )
    print(f"SUCCESS: pinned root ready at {root}", flush=True)


def gpu_metadata() -> dict:
    import torch
    import transformers
    import triton
    from uuid import UUID

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    p = torch.cuda.get_device_properties(0)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"BF16 not supported on {p.name}")
    uid_str = "unknown"
    try:
        uid_str = str(UUID(str(getattr(p, "uuid", "")).removeprefix("GPU-")))
    except Exception:
        try:
            uid_str = str(UUID(torch.cuda._raw_device_uuid_nvml()[0].removeprefix("GPU-")))
        except Exception:
            pass
    driver = "unknown"
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).splitlines()[0].strip()
    except Exception:
        pass
    return {
        "gpu": p.name,
        "uuid": uid_str,
        "memory_bytes": p.total_memory,
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "triton": str(triton.__version__),
        "transformers": str(transformers.__version__),
        "driver": driver,
        "host": platform.node(),
        "target": TARGET_REV,
        "protocol": PROTOCOL,
    }


def qualify_and_bind(net, weights, warm, eos: set[int], capacity: int):
    import gc
    import torch
    from .best import audit
    from .cache_cost import PREFIXES
    from .complete_math import validate_search
    from .controlled import tiles
    from .graphdraft import prepare
    from .grouped_qwen import CacheQwen
    from .pilot import run_one
    from .tree import TreeQwen
    from .verify_latency import prepare_prefix, require_equal

    checks: dict = {}
    checks["matrix"] = tiles(net)
    checks["search_audit_cases"] = validate_search()

    cached = CacheQwen(net, capacity=capacity, fixed=True, ordered=True)
    cached.uniform_norm = cached.uniform_silu = True
    cached.capture((1, 8, 12, 16, 32))
    cached.capture_tree(k=31, shared=True)

    original = TreeQwen(net, capacity=capacity, fixed=True, ordered=True)
    original.uniform_norm = original.uniform_silu = True
    original.capture((1, 8, 12, 16, 32))
    original.capture_tree(k=31, shared=True)

    policies = [p for _, p in ARMS[1:]]
    drafts = prepare(weights, "dspine", policies, cached)

    # Check fused cache equivalence on graph-15 and tree policies (skip graph-31 in prepare_prefix).
    check_drafts = {p: d for p, d in drafts.items() if p != "graph-31"}
    history = warm[0][1]
    checked_prefixes = []
    for n in PREFIXES:
        if n >= capacity - 64:
            continue
        prompt = history.repeat(1, 1 + n // history.size(1))[:, :n].contiguous()
        prepare_prefix({"original": original, "cache": cached}, check_drafts, prompt)
        checked_prefixes.append(n)
    checks["fused_cache_prefixes"] = checked_prefixes

    del original
    gc.collect()
    torch.cuda.empty_cache()

    grid_rows = []
    for j, (_, prompt) in enumerate(warm):
        n = prompt.size(1)
        pos = cached.all_pos[None]
        y = cached(prompt, pos[:, :n], cached.make_cache(), True, True, logits_to_keep=1)
        tokens = torch.cat([prompt, y.logits[:, -1].argmax(-1, keepdim=True)], 1)
        for policy in policies:
            if not policy.startswith("graph-tree-"):
                continue
            width = ARM_COMPUTED_WIDTH[f"dspine/{policy}"]
            depth = ARM_DEPTH[f"dspine/{policy}"]
            draft = drafts[policy]
            draft.begin(tokens, y, pos, n)
            block, _ = draft.propose(tokens, n)
            cand, logits = draft.refiner.last_grid
            tree = draft.refiner.tree
            if (
                cand.shape != (1, width, 16)
                or logits.shape != (1, width, 16, 16)
                or block.ids.shape != (1, 31)
                or int(tree.depth.max()) > depth
            ):
                raise ValueError(f"Wrong DSpine grid or depth for {policy}")
            audit(tree, logits[:, :depth].float().log_softmax(-1))
            require_equal(block.ids, tree.tokens(cand), f"extracted candidates {policy}")
            grid_rows.append({"prompt": j, "policy": policy, "width": width, "depth": depth})
    checks["depth_grids"] = grid_rows

    methods = {("target", "serial"): (cached, None)}
    for p in policies:
        methods[("dspine", p)] = (cached, drafts[p])

    warm_outputs = {}
    for (k, p), (dec, dr) in methods.items():
        hashes = []
        for _, prompt in warm:
            rec = run_one(dec, dr, p, prompt, 32, eos, audit=True)
            hashes.append(json_digest(rec["ids"]))
        warm_outputs[f"{k}/{p}"] = hashes
    for name, hashes in warm_outputs.items():
        if hashes != warm_outputs["target/serial"]:
            raise ValueError(f"Warmup mismatch vs target/serial for {name}")
    checks["warmup_outputs"] = warm_outputs
    print("QUALIFICATION PASSED:", checks["fused_cache_prefixes"], "prefixes,", len(grid_rows), "grids", flush=True)
    return methods, checks


def run_task_eval(
    task_name: str,
    items: list[EvalItem],
    encoded_prompts: list,
    methods: dict,
    eos: set[int],
    out_dir: Path,
    *,
    cap: int = CAP,
    repeats: int = 2,
) -> dict:
    from .joint import order_for
    from .pilot import append, run_one

    timing_path = out_dir / f"{task_name}_timing.jsonl"
    done: set[tuple[str, int, int]] = set()
    path_sigs: dict[tuple[str, int], tuple] = {}
    exact_failures = 0
    repeat_drift = 0

    if timing_path.exists():
        for line in timing_path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            done.add((r["method"], r["repeat"], r["index"]))
            path_sigs[(r["method"], r["index"])] = (r["rounds"], r["accepted"], r["trace"])
        print(f"Resuming {task_name}: {len(done)} completed records found", flush=True)

    with timing_path.open("a") as stream:
        for rep in range(repeats):
            indices = list(range(len(items))) if rep % 2 == 0 else list(reversed(range(len(items))))
            for i in indices:
                it = items[i]
                prompt = encoded_prompts[i]
                seq = order_for(methods, f"{task_name}:{it.id}", rep)
                if all((f"{k}/{p}", rep, i) in done for k, p in seq):
                    continue
                row_summary = []
                for pos, (k, p) in enumerate(seq):
                    mname = f"{k}/{p}"
                    if (mname, rep, i) in done:
                        continue
                    dec, dr = methods[(k, p)]
                    res = run_one(dec, dr, p, prompt, cap, eos, audit=False)
                    trace_sha = json_digest(res["events"])
                    rec = {
                        "task": task_name,
                        "method": mname,
                        "repeat": rep,
                        "index": i,
                        "order": pos,
                        "prompt_id": it.id,
                        "prompt_tokens": int(prompt.size(1)),
                        "seconds": res["seconds"],
                        "ids": res["ids"],
                        "rounds": res["rounds"],
                        "accepted": res["accepted"],
                        "trace": trace_sha,
                    }
                    append(stream, rec)
                    done.add((mname, rep, i))
                    if (mname, i) in path_sigs:
                        if path_sigs[(mname, i)] != (res["rounds"], res["accepted"], trace_sha):
                            repeat_drift += 1
                    else:
                        path_sigs[(mname, i)] = (res["rounds"], res["accepted"], trace_sha)
                    tps = len(res["ids"]) / res["seconds"]
                    short = (
                        mname.split("/")[-1]
                        .replace("graph-tree-best31-d31-first31-flex-shared", "T31")
                        .replace("graph-tree-best31-flex-shared", "T15")
                        .replace("graph-15", "C15")
                        .replace("graph-31", "C31")
                    )
                    row_summary.append(f"{short}:{tps:.0f}")
                print(
                    f"[{task_name} r{rep} i{i:02d}/{len(items)-1} {it.stratum}] "
                    + " | ".join(row_summary),
                    flush=True,
                )

    all_rows = [json.loads(line) for line in timing_path.read_text().splitlines() if line.strip()]
    by_key = {(r["method"], r["repeat"], r["index"]): r for r in all_rows}
    for r in all_rows:
        serial = by_key[("target/serial", r["repeat"], r["index"])]
        if r["ids"] != serial["ids"]:
            exact_failures += 1
    return {
        "records": len(all_rows),
        "exact_match_failures": exact_failures,
        "repeat_path_drifts": repeat_drift,
    }


def cmd_run(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer
    from .artifacts import read, snapshot, source, target_model
    from .rivals import load_rival

    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False

    meta = gpu_metadata()
    print("GPU:", json.dumps(meta, indent=2), flush=True)
    source(args.root)
    qwen_path = snapshot(args.root)
    tok = AutoTokenizer.from_pretrained(qwen_path, local_files_only=True, trust_remote_code=False)
    eos_list = sorted(read(qwen_path / "generation_config.json")["eos_token_id"])
    eos_set = set(eos_list)

    repo_root = Path(__file__).resolve().parents[2]
    gsm_items, he_items, mt_items, panel_meta = build_unseen_items(
        repo_root,
        args.root / "heldout-data",
        n_gsm8k=args.gsm8k,
        n_humaneval=args.humaneval,
        n_mtbench=args.mtbench,
    )
    print(
        "Panels built:",
        json.dumps(
            {
                k: {kk: vv for kk, vv in v.items() if kk != "selected_ids"}
                for k, v in panel_meta.items()
                if isinstance(v, dict)
            }
        ),
        flush=True,
    )

    he_ctrl = verify_humaneval_grader(he_items, timeout_s=args.he_timeout) if he_items else None
    if he_ctrl is not None:
        print("HumanEval grader control PASSED:", he_ctrl, flush=True)

    def encode_all(items: list[EvalItem]) -> list:
        out = []
        for it in items:
            ids = list(
                tok.apply_chat_template(
                    [{"role": "user", "content": it.message}],
                    tokenize=True,
                    return_dict=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
            out.append(torch.tensor([ids], dtype=torch.long, device="cuda"))
        return out

    warm_tensors = [
        (
            str(j),
            torch.tensor(
                [
                    list(
                        tok.apply_chat_template(
                            [{"role": "user", "content": text}],
                            tokenize=True,
                            return_dict=False,
                            add_generation_prompt=True,
                            enable_thinking=False,
                        )
                    )
                ],
                dtype=torch.long,
                device="cuda",
            ),
        )
        for j, text in enumerate(WARM_PROMPTS)
    ]
    gsm_tensors = encode_all(gsm_items)
    he_tensors = encode_all(he_items)
    mt_tensors = encode_all(mt_items)

    all_t = gsm_tensors + he_tensors + mt_tensors + [x[1] for x in warm_tensors]
    max_prompt = max(t.size(1) for t in all_t)
    needed = max_prompt + args.cap + 64
    capacity = max(MIN_CAPACITY, ((needed + 63) // 64) * 64)
    print(f"Max prompt tokens={max_prompt}, KV capacity={capacity}", flush=True)

    net = target_model(qwen_path, disable_mmap=True)
    weights, dspine_rev = load_rival(args.root, "dspine", net)
    meta["dspine_revision"] = dspine_rev
    meta["kv_capacity"] = capacity
    meta["max_new_tokens"] = args.cap
    meta["repeats"] = args.repeats

    with torch.inference_mode():
        methods, qual_checks = qualify_and_bind(net, weights, warm_tensors, eos_set, capacity)
        torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        audits: dict = {}
        for tname, items, tensors in (
            ("gsm8k", gsm_items, gsm_tensors),
            ("humaneval", he_items, he_tensors),
            ("mt-bench", mt_items, mt_tensors),
        ):
            if items:
                audits[tname] = run_task_eval(
                    tname, items, tensors, methods, eos_set, args.out, cap=args.cap, repeats=args.repeats
                )
        wall_s = time.perf_counter() - t0
        peak_bytes = int(torch.cuda.max_memory_allocated())

    audits["exact_match_failures"] = sum(v["exact_match_failures"] for v in audits.values() if isinstance(v, dict))
    audits["repeat_path_drifts"] = sum(v["repeat_path_drifts"] for v in audits.values() if isinstance(v, dict))
    receipt = {
        "hardware": meta,
        "panels": panel_meta,
        "humaneval_grader_control": he_ctrl,
        "qualification": qual_checks,
        "audits": audits,
        "eval_wall_seconds": wall_s,
        "peak_gpu_bytes": peak_bytes,
    }
    totals, comps, shap = summarize_and_export(
        args.out, gsm_items, he_items, mt_items, tok, eos_list, receipt, timeout_s=args.he_timeout
    )
    print("\n=== TOTALS ===", flush=True)
    print(export_csv(totals), flush=True)
    print("=== SHAPLEY ===", flush=True)
    print(export_csv(shap), flush=True)
    print("=== COMPARISONS ===", flush=True)
    print(export_csv(comps), flush=True)
    if receipt["audits"]["exact_match_failures"] != 0:
        raise SystemExit(
            f"ERROR: {receipt['audits']['exact_match_failures']} exact token mismatches detected!"
        )


def cmd_score(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer
    from .artifacts import read, snapshot

    qwen_path = snapshot(args.root)
    tok = AutoTokenizer.from_pretrained(qwen_path, local_files_only=True, trust_remote_code=False)
    eos_list = sorted(read(qwen_path / "generation_config.json")["eos_token_id"])
    repo_root = Path(__file__).resolve().parents[2]
    gsm_items, he_items, mt_items, panel_meta = build_unseen_items(
        repo_root, args.root / "heldout-data",
        n_gsm8k=args.gsm8k, n_humaneval=args.humaneval, n_mtbench=args.mtbench,
    )
    receipt = (
        json.loads((args.out / "receipt.json").read_text())
        if (args.out / "receipt.json").exists()
        else {"panels": panel_meta}
    )
    totals, comps, shap = summarize_and_export(
        args.out, gsm_items, he_items, mt_items, tok, eos_list, receipt, timeout_s=args.he_timeout
    )
    print(export_csv(totals), flush=True)
    print(export_csv(shap), flush=True)
    print(export_csv(comps), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("prepare-assets")
    pa.add_argument("--root", type=Path, required=True)

    pr = sub.add_parser("run")
    pr.add_argument("--root", type=Path, required=True)
    pr.add_argument("--out", type=Path, required=True)
    pr.add_argument("--gsm8k", type=int, default=96)
    pr.add_argument("--humaneval", type=int, default=48)
    pr.add_argument("--mtbench", type=int, default=48)
    pr.add_argument("--cap", type=int, default=CAP)
    pr.add_argument("--repeats", type=int, default=2)
    pr.add_argument("--he-timeout", type=float, default=10.0)

    ps = sub.add_parser("score")
    ps.add_argument("--root", type=Path, required=True)
    ps.add_argument("--out", type=Path, required=True)
    ps.add_argument("--gsm8k", type=int, default=96)
    ps.add_argument("--humaneval", type=int, default=48)
    ps.add_argument("--mtbench", type=int, default=48)
    ps.add_argument("--he-timeout", type=float, default=10.0)

    args = p.parse_args()
    if args.cmd == "prepare-assets":
        prepare_colab_root(args.root)
    elif args.cmd == "run":
        cmd_run(args)
    else:
        cmd_score(args)


if __name__ == "__main__":
    main()
