"""Tests for the V5-R001 H1 sample freeze, evaluation driver and canonical analyzer."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RECIPE_DIR = ROOT / "third_party/kimina-prover-rl/recipe/kimina_prover_rl"
for _path in (ROOT / "scripts", ROOT / "src", RECIPE_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import v5_h1_build_pool as B
import v5_process_oracle as O
import v5_r001_analyze as A
import v5_r001_eval as E
import v5_r001_h1_sample as H

from tinylean_rl.verifier.policy import VerifyOutcome

TOKENIZER_DIR = ROOT / "models/weights/kimina_distill_0_6b"


# --------------------------------------------------------------------------------------
# H1 sample freeze
# --------------------------------------------------------------------------------------


def _raw_formal(name: str) -> str:
    return f"import Mathlib\n\ntheorem {name} : True := by sorry"


def _canonical(raw: str) -> str:
    text, reason, _name = B.canonicalize(B.normalize(raw))
    assert reason is None
    return text


def _build_h1_fixture(tmp_path: Path, n_candidates: int = 3):
    pytest.importorskip("pyarrow")
    import pandas as pd

    rows = []
    corpus_rows = []
    for i in range(n_candidates):
        raw = _raw_formal(f"fixture_{i}")
        canonical = _canonical(raw)
        sid = hashlib.sha256(canonical.encode()).hexdigest()
        corpus_rows.append({"formal_statement": raw, "problem": f"prove demo {i}"})
        rows.append(
            {
                "rank": i + 1,
                "statement_id": sid,
                "component_id": f"comp{i}",
                "check_text": canonical + "\n  sorry",
                "source": "fixture",
                "problem_type": "Algebra",
                "ground_truth_type": "",
                "prompt_len_placeholder": 0,
            }
        )
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))
    for row, corpus_row in zip(rows, corpus_rows):
        canonical = row["check_text"][: -len("\n  sorry")]
        statement = H.statement_for_prompt(canonical)
        messages = B.prompt_messages(corpus_row["problem"], statement)
        row["prompt_len_placeholder"] = len(
            tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        )

    corpus_path = tmp_path / "corpus.parquet"
    pd.DataFrame(corpus_rows).to_parquet(corpus_path)
    candidates_path = tmp_path / "candidates.jsonl"
    with candidates_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    sids = sorted(row["statement_id"] for row in rows)
    problems = {row["statement_id"]: corpus_row["problem"] for row, corpus_row in zip(rows, corpus_rows)}
    pool_path = tmp_path / "pool.json"
    pool_path.write_text(
        json.dumps({"pool_hash": "fixture-pool", "verified": {"representatives": sids}})
    )
    return pool_path, candidates_path, corpus_path, sids, problems


def test_h1_sample_freeze_selects_first_n_hash_order(tmp_path: Path) -> None:
    if not (TOKENIZER_DIR / "tokenizer.json").exists():
        pytest.skip("frozen tokenizer not present")
    pool_path, candidates_path, corpus_path, sids, problems = _build_h1_fixture(
        tmp_path, n_candidates=3
    )
    payload = H.freeze_sample(
        n=2,
        pool_path=pool_path,
        candidates_path=candidates_path,
        corpus_path=corpus_path,
        tokenizer_dir=TOKENIZER_DIR,
    )
    assert payload["n"] == 2
    assert [t["statement_id"] for t in payload["theorems"]] == sids[:2]
    assert payload["sample_sha256"] == hashlib.sha256("\n".join(sids[:2]).encode()).hexdigest()
    assert payload["theta0_outcomes_used"] == 0 and payload["sealed_reserve_touched"] == 0
    assert payload["checks"]["unique_components"]
    assert payload["checks"]["prompt_tokens_match_placeholder"]
    first = payload["theorems"][0]
    assert first["problem"] == problems[first["statement_id"]]
    assert first["formal_statement"].endswith(":= by sorry")
    assert first["prompt"].endswith("<|im_start|>assistant\n")


# --------------------------------------------------------------------------------------
# evaluation: candidate scoring + summaries
# --------------------------------------------------------------------------------------

FORMAL = "import Mathlib\nset_option autoImplicit false\ntheorem demo : True := by sorry"
RESPONSE_OK = (
    "<think>prove it</think>\n```lean4\n"
    "import Mathlib\nset_option autoImplicit false\ntheorem demo : True := by\n  simp\n```"
)


def tactic_node() -> dict:
    return {
        "node": {
            "name": "Lean.Parser.Tactic.simp",
            "stx": {
                "range": {
                    "start": {"line": 2, "column": 2},
                    "finish": {"line": 2, "column": 6},
                },
                "pp": "simp",
            },
            "goalsBefore": ["g"],
            "goalsAfter": [],
        }
    }


class FakeOracle:
    def __init__(self, item=None):
        self.item = item
        self.calls: list[tuple[str, str]] = []

    def verify_raw(self, pred, custom_id):
        self.calls.append((pred, custom_id))
        classified = O.classify_result_item(self.item)
        return {
            "item": self.item,
            "classified": classified,
            "attempts": [{"attempt": 0, "outcome": classified.outcome.value}],
            "seconds": 0.01,
        }

    def require_healthy(self):
        return None


def test_evaluate_candidate_no_code_sentinel() -> None:
    oracle = FakeOracle()
    result = E.evaluate_candidate(
        raw_text="<think>no proof</think>", formal_statement=FORMAL, oracle_client=oracle,
        custom_id="c",
    )
    assert result["outcome"] == E.NO_CODE and result["submitted"] is False
    assert result["verified"] is False and oracle.calls == []


def test_evaluate_candidate_verified() -> None:
    item = {"custom_id": "c", "response": {"messages": [], "sorries": [], "infotree": [tactic_node()]}}
    oracle = FakeOracle(item)
    result = E.evaluate_candidate(
        raw_text=RESPONSE_OK, formal_statement=FORMAL, oracle_client=oracle, custom_id="c"
    )
    assert len(oracle.calls) == 1 and oracle.calls[0][1] == "c"
    assert result["outcome"] == VerifyOutcome.VERIFIED.value
    assert result["verified"] is True and result["infra"] is False
    assert result["n_tactics"] == 1


def test_evaluate_candidate_infrastructure_is_censored() -> None:
    oracle = FakeOracle({"custom_id": "c", "error": "timed out"})
    result = E.evaluate_candidate(
        raw_text=RESPONSE_OK, formal_statement=FORMAL, oracle_client=oracle, custom_id="c"
    )
    assert result["infra"] is True and result["verified"] is False


def test_summarize_records_counts_and_lengths() -> None:
    def record(i, j, verified, infra=False, tokens=100, tactics=2, truncated=False, eos=True):
        return {
            "theorem_index": i,
            "sample_index": j,
            "verified": verified,
            "infra": infra,
            "outcome": "verified" if verified else ("verifier_timeout" if infra else "lean_error"),
            "generated_tokens": tokens,
            "n_tactics": tactics,
            "truncated": truncated,
            "natural_termination": eos,
        }

    records = [
        record(0, 0, True, tokens=50),
        record(0, 1, False, tokens=150),
        record(1, 0, True, tokens=70),
        record(1, 1, False, infra=True, tokens=200, truncated=True, eos=False),
    ]
    summary = E.summarize_records(records, n_theorems=2, samples_per_theorem=2)
    assert summary["verified_candidates"] == 2
    assert summary["candidate_verified_rate"] == 0.5
    assert summary["theorem_rate_mean"] == 0.5
    assert summary["pass_at_n_count"] == 2
    assert summary["infra_censored"] == 1 and summary["censoring_rate"] == 0.25
    assert summary["length"]["truncated_rate"] == 0.25
    assert summary["length"]["eos_rate"] == 0.75
    assert summary["length"]["successful_tokens_mean"] == 60.0
    assert summary["length"]["tokens_max"] == 200


# --------------------------------------------------------------------------------------
# canonical analyzer
# --------------------------------------------------------------------------------------


def _eval_payload(label: str, counts: list[int], *, samples: int = 2, tokens: float = 100.0) -> dict:
    records = []
    for i, k in enumerate(counts):
        for j in range(samples):
            verified = j < k
            records.append(
                {
                    "theorem_index": i,
                    "sample_index": j,
                    "verified": verified,
                    "infra": False,
                    "outcome": "verified" if verified else "lean_error",
                    "generated_tokens": int(tokens),
                    "n_tactics": 1,
                    "truncated": False,
                    "natural_termination": True,
                }
            )
    n = len(counts)
    return {
        "summary": {
            "n_theorems": n,
            "samples_per_theorem": samples,
            "verified_candidates": sum(counts),
            "candidate_verified_rate": sum(counts) / (n * samples),
            "theorem_rate_mean": sum(counts) / (n * samples),
            "pass_at_n_count": sum(1 for k in counts if k >= 1),
            "pass_at_n": sum(1 for k in counts if k >= 1) / n,
            "infra_censored": 0,
            "censoring_rate": 0.0,
            "length": {
                "tokens_mean": tokens,
                "tokens_p95": tokens,
                "truncated_rate": 0.0,
                "eos_rate": 1.0,
                "tactics_mean": 1.0,
            },
        },
        "sample": {"sample_sha256": "sha-fixture", "n": n},
        "model": {"label": label},
        "settings": {},
        "records": records,
    }


def _write_evals(tmp_path: Path) -> tuple[Path, dict[str, Path]]:
    sample_path = tmp_path / "sample.json"
    sample_path.write_text(
        json.dumps(
            {
                "sample_sha256": "sha-fixture",
                "theorems": [
                    {"theorem_index": i, "component_id": f"comp{i}"} for i in range(4)
                ],
            }
        )
    )
    counts = {
        "theta0": [0, 0, 1, 0],
        "control-seed1": [0, 1, 2, 0],
        "treatment-seed1": [1, 1, 2, 1],
        "control-seed2": [0, 0, 1, 0],
        "treatment-seed2": [0, 1, 1, 0],
    }
    paths = {}
    for label, values in counts.items():
        path = tmp_path / f"{label}.json"
        tokens = 120.0 if label.startswith("treatment") else 100.0
        path.write_text(json.dumps(_eval_payload(label, values, tokens=tokens)))
        paths[label] = path
    return sample_path, paths


def test_analyzer_paired_and_pooled_numbers(tmp_path: Path) -> None:
    sample_path, paths = _write_evals(tmp_path)
    payload = A.analyze(sample_path=sample_path, eval_paths=paths)
    assert payload["taxonomy"]["classification"] == "UNFROZEN_THRESHOLD"
    per_seed = payload["primary_endpoint"]["per_seed"]
    assert per_seed["seed1"]["continuous"]["mean_delta_rate"] == pytest.approx(0.25)
    assert per_seed["seed2"]["continuous"]["mean_delta_rate"] == pytest.approx(0.125)
    assert per_seed["seed1"]["binary_pass_at_n"]["n_favor"] == 2
    assert per_seed["seed1"]["binary_pass_at_n"]["p_one_sided"] == pytest.approx(0.25)
    pooled = payload["primary_endpoint"]["pooled"]
    assert pooled["continuous"]["mean_delta_rate"] == pytest.approx(0.1875)
    assert pooled["continuous"]["ci_low"] <= pooled["continuous"]["mean_delta_rate"]
    assert pooled["continuous"]["sign_flip_p"] == pytest.approx(0.125)
    assert pooled["binary_pass_at_n"]["n_favor"] == 3
    assert pooled["binary_pass_at_n"]["p_one_sided"] == pytest.approx(0.125)
    contrast = payload["length_safety"]["contrast_treatment_minus_control"]
    assert contrast["tokens_mean"] == pytest.approx(20.0)


def test_analyzer_rejects_sample_mismatch(tmp_path: Path) -> None:
    sample_path, paths = _write_evals(tmp_path)
    bad = json.loads(paths["theta0"].read_text())
    bad["sample"]["sample_sha256"] = "other-sample"
    paths["theta0"].write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="different sample"):
        A.analyze(sample_path=sample_path, eval_paths=paths)


def test_classify_taxonomy_rules() -> None:
    go = A.classify(
        practical_gate=0.03, delta_rate=0.05, ci_low=0.01, sign_flip_p=0.01,
        mechanism_changed=True, inconclusive_reasons=[],
    )
    assert go == "A_CAPABILITY_GO"
    process_only = A.classify(
        practical_gate=0.03, delta_rate=0.01, ci_low=-0.01, sign_flip_p=0.4,
        mechanism_changed=True, inconclusive_reasons=[],
    )
    assert process_only == "B_PROCESS_ONLY"
    none = A.classify(
        practical_gate=0.03, delta_rate=0.0, ci_low=-0.02, sign_flip_p=0.9,
        mechanism_changed=False, inconclusive_reasons=[],
    )
    assert none == "C_NO_METHOD_GAIN"
    inconclusive = A.classify(
        practical_gate=0.03, delta_rate=0.05, ci_low=0.01, sign_flip_p=0.01,
        mechanism_changed=False, inconclusive_reasons=["censoring"],
    )
    assert inconclusive == "D_INCONCLUSIVE"
    assert (
        A.classify(
            practical_gate=None, delta_rate=0.05, ci_low=0.01, sign_flip_p=0.01,
            mechanism_changed=True, inconclusive_reasons=[],
        )
        == "UNFROZEN_THRESHOLD"
    )


def test_pipeline_completion_helpers(tmp_path: Path, monkeypatch) -> None:
    import v5_r001_pipeline as P

    monkeypatch.setattr(P, "EVAL", tmp_path / "eval")
    monkeypatch.setattr(P, "RUNS", tmp_path / "runs")
    assert P.eval_complete("control-seed1") is False
    payload = {"summary": {"candidates": P.N_THEOREMS * P.SAMPLES_PER_THEOREM}}
    P.EVAL.mkdir(parents=True, exist_ok=True)
    for label in ("control-seed1", "treatment-seed1", "control-seed2"):
        (P.EVAL / f"{label}.json").write_text(json.dumps(payload))
    assert P.eval_complete("control-seed1") is True
    assert P.completed_seed_pairs() == [1]
    (P.EVAL / "treatment-seed2.json").write_text(json.dumps(payload))
    assert P.completed_seed_pairs() == [1, 2]


def test_pipeline_wait_returns_on_success_and_failure(monkeypatch) -> None:
    import v5_r001_pipeline as P

    monkeypatch.setattr(P, "training_state", lambda: {r: "SUCCESS" for r in P.SEED_RUNS})
    assert P.wait_for_training() is True

    monkeypatch.setattr(
        P,
        "training_state",
        lambda: {**{r: None for r in P.SEED_RUNS}, "control-seed1": "FAILED"},
    )
    assert P.wait_for_training() is False
