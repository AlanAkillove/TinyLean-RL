#!/usr/bin/env python3
"""V5-R001 H1 holdout sample freeze (N = 192) from the verified pool.

Selection rule (draft §14.2/§14.3, `V5-R002`-free): one theorem per family component — the
pool's ``verified.representatives`` are the lexicographically smallest statement_id per
component, sorted ascending = deterministic hash order — and the sample is the **first N** of
that frozen order. No model output is involved (``theta0_outcomes_used: 0``); the V3 sealed
reserve is untouched (``sealed_reserve_touched: 0``).

Each sampled theorem carries the frozen evaluation prompt: the V1 chat template
(`system` + `# Problem` / `# Formal Statement` user turn) applied to the natural-language
problem rejoined from the NuminaMath-LEAN corpus by canonical-statement hash and to the
canonical statement completed to ``:= by sorry`` (the exact text the compile scan validated;
``prompt_tokens`` must reproduce the pool's recorded ``prompt_len_placeholder``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "scripts", ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import v5_h1_build_pool as B

POOL_DEFAULT = "experiments/manifests/v5/h1_holdout_pool.json"
CANDIDATES_DEFAULT = "experiments/results/v5_h1/h1_candidates.jsonl"
CORPUS_DEFAULT = "data/raw/numinamath_lean/data/train-00000-of-00001.parquet"
TOKENIZER_DEFAULT = "models/weights/kimina_distill_0_6b"
OUT_DEFAULT = "experiments/manifests/v5/v5_r001_h1_sample.json"
CHECK_SUFFIX = "\n  sorry"
MAX_PROMPT_TOKENS = 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_from_check_text(check_text: str) -> str:
    """Invert ``check_text = f"{canonical}\\n  sorry"`` (H1 builder)."""

    if not check_text.endswith(CHECK_SUFFIX):
        raise ValueError("unexpected check_text shape")
    return check_text[: -len(CHECK_SUFFIX)]


def statement_for_prompt(canonical: str) -> str:
    """The canonical statement completed to the ``:= by sorry`` placeholder the pool audited."""

    return re.sub(r":=\s*by$", ":= by sorry", canonical)


def build_problem_map(corpus: Path, wanted: set[str]) -> dict[str, str]:
    """Map canonical-statement sha256 -> natural-language problem (NuminaMath-LEAN corpus)."""

    from pyarrow import parquet

    table = parquet.read_table(str(corpus), columns=["formal_statement", "problem"])
    formals = table.column("formal_statement").to_pylist()
    problems = table.column("problem").to_pylist()
    found: dict[str, str] = {}
    for raw, problem in zip(formals, problems):
        text, reason, _name = B.canonicalize(B.normalize(raw or ""))
        if reason:
            continue
        sid = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if sid in wanted and sid not in found:
            found[sid] = "" if problem is None else str(problem)
            if len(found) == len(wanted):
                break
    return found


def freeze_sample(
    *,
    n: int,
    pool_path: Path,
    candidates_path: Path,
    corpus_path: Path,
    tokenizer_dir: Path,
) -> dict[str, Any]:
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    representatives = list(pool["verified"]["representatives"])
    if representatives != sorted(representatives):
        raise SystemExit("pool representatives are not in ascending hash order")
    if not 0 < n <= len(representatives):
        raise SystemExit(f"n={n} outside the pool capacity {len(representatives)}")
    sample_ids = representatives[:n]
    wanted = set(sample_ids)

    candidates: dict[str, dict[str, Any]] = {}
    with candidates_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["statement_id"] in wanted:
                candidates[row["statement_id"]] = row
    missing_candidates = sorted(wanted - set(candidates))
    if missing_candidates:
        raise SystemExit(f"candidates missing from {candidates_path}: {missing_candidates[:3]}")

    problems = build_problem_map(corpus_path, wanted)
    missing_problems = sorted(wanted - set(problems))
    if missing_problems:
        raise SystemExit(f"problems missing from {corpus_path}: {missing_problems[:3]}")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    theorems: list[dict[str, Any]] = []
    token_mismatches: list[int] = []
    overlong: list[int] = []
    for index, sid in enumerate(sample_ids):
        candidate = candidates[sid]
        canonical = canonical_from_check_text(candidate["check_text"])
        formal_statement = statement_for_prompt(canonical)
        messages = B.prompt_messages(problems[sid], formal_statement)
        prompt_text = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        prompt_tokens = len(tokenizer.apply_chat_template(messages, add_generation_prompt=True))
        if prompt_tokens != int(candidate["prompt_len_placeholder"]):
            token_mismatches.append(index)
        if prompt_tokens > MAX_PROMPT_TOKENS:
            overlong.append(index)
        theorems.append(
            {
                "theorem_index": index,
                "statement_id": sid,
                "component_id": candidate["component_id"],
                "rank": candidate["rank"],
                "source": candidate.get("source", ""),
                "problem_type": candidate.get("problem_type", ""),
                "ground_truth_type": candidate.get("ground_truth_type", ""),
                "problem": problems[sid],
                "formal_statement": formal_statement,
                "check_text": candidate["check_text"],
                "prompt": prompt_text,
                "prompt_tokens": prompt_tokens,
                "prompt_len_placeholder": int(candidate["prompt_len_placeholder"]),
            }
        )

    components = [item["component_id"] for item in theorems]
    checks = {
        "unique_components": len(set(components)) == n,
        "prompt_tokens_match_placeholder": not token_mismatches,
        "prompt_tokens_le_1024": not overlong,
        "all_sources_have_problem": all(bool(item["problem"]) for item in theorems),
    }
    if not (checks["unique_components"] and checks["prompt_tokens_match_placeholder"]):
        raise SystemExit(f"sample checks failed: {checks} (mismatch={token_mismatches[:5]})")

    return {
        "artifact_type": "v5_r001_h1_sample",
        "stage": "V5-R001-H1-SAMPLE-FROZEN",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n": n,
        "selection_rule": (
            "first N of verified.representatives in ascending statement_id (sha256 hash) order: "
            "one theorem per family component; no model output"
        ),
        "pool": {
            "path": str(pool_path),
            "file_sha256": sha256_file(pool_path),
            "pool_hash": pool.get("pool_hash"),
        },
        "candidates": {"path": str(candidates_path), "file_sha256": sha256_file(candidates_path)},
        "corpus": {"path": str(corpus_path), "file_sha256": sha256_file(corpus_path)},
        "tokenizer": str(tokenizer_dir),
        "sample_sha256": hashlib.sha256("\n".join(sample_ids).encode()).hexdigest(),
        "theta0_outcomes_used": 0,
        "sealed_reserve_touched": 0,
        "checks": checks,
        "theorems": theorems,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="V5-R001 H1 holdout sample freeze")
    parser.add_argument("--n", type=int, default=192)
    parser.add_argument("--pool", default=POOL_DEFAULT)
    parser.add_argument("--candidates", default=CANDIDATES_DEFAULT)
    parser.add_argument("--corpus", default=CORPUS_DEFAULT)
    parser.add_argument("--tokenizer", default=TOKENIZER_DEFAULT)
    parser.add_argument("--out", default=OUT_DEFAULT)
    args = parser.parse_args(argv)

    payload = freeze_sample(
        n=args.n,
        pool_path=ROOT / args.pool,
        candidates_path=ROOT / args.candidates,
        corpus_path=ROOT / args.corpus,
        tokenizer_dir=ROOT / args.tokenizer,
    )
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "out": args.out,
                "n": payload["n"],
                "sample_sha256": payload["sample_sha256"],
                "checks": payload["checks"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
