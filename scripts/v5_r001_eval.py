#!/usr/bin/env python3
"""V5-R001 H1 holdout evaluation driver (draft §11/§12, formal plan §4 step 4).

Evaluates ONE model directory on the frozen H1 sample (``v5_r001_h1_sample.json``): vLLM
offline generation with the frozen sampling protocol (temperature 1.0, top_p 1.0, max_tokens
4096, n=8 per theorem, per-(theorem, sample) seed schedule ``seed_base + theorem_index*8 +
sample_index``), the training-reward proof extraction (``extract_proof_from_text``), and the
pinned oracle verification (``OracleClient.verify_raw`` + the same P001 Amendment-A recovery
semantics as the reward path). The evaluation is **blind to the process channel**: only the
verdict (verified / not) enters the capability endpoints; the info tree is used only for the
length diagnostics (tactic count).

Subcommands:
  run      evaluate one model directory -> <out>.json (+ resumable <out>.partial.json)
  export   export an FSDP checkpoint's ``actor/`` directory to a HuggingFace model directory

Output record per candidate: theorem/sample indices, statement_id, seed, token counts,
finish reason, raw output, extracted pred, submitted, outcome, verified, infra, attempts,
verify seconds, tactic count.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RECIPE_DIR = ROOT / "third_party/kimina-prover-rl/recipe/kimina_prover_rl"
for _path in (ROOT / "scripts", ROOT / "src", RECIPE_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import v5_p001_spec as S
import v5_process_oracle as O
import v5_r001_reward as RW
from kimina_prover_rl.reward.proof_utils import extract_proof_from_text

from tinylean_rl.evaluation.resume import ResumeError, chunk_start_offset, load_resume_state
from tinylean_rl.verifier.policy import VerifyOutcome

SAMPLE_DEFAULT = "experiments/manifests/v5/v5_r001_h1_sample.json"
SEED_BASE = 20260917
SEED_GROUP_SIZE = 8
SAMPLES_PER_THEOREM = 8
TEMPERATURE = 1.0
TOP_P = 1.0
MAX_NEW_TOKENS = 4096
MAX_MODEL_LEN = 5120
NO_CODE = "no_code"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _pct(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    index = min(len(sorted_values) - 1, max(0, round(fraction * (len(sorted_values) - 1))))
    return float(sorted_values[index])


def summarize_records(
    records: list[dict[str, Any]], *, n_theorems: int, samples_per_theorem: int
) -> dict[str, Any]:
    """Per-model outcome and length summary from the candidate records (pure)."""

    by_theorem: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_theorem[int(record["theorem_index"])].append(record)
    k = [sum(1 for r in by_theorem[i] if r["verified"]) for i in range(n_theorems)]
    total = len(records)
    verified = int(sum(k))
    infra = sum(1 for r in records if r.get("infra"))
    no_code = sum(1 for r in records if r.get("outcome") == NO_CODE)
    tokens = sorted(int(r.get("generated_tokens") or 0) for r in records)
    solved_lengths = sorted(
        int(r.get("generated_tokens") or 0) for r in records if r.get("verified")
    )
    failed_lengths = sorted(
        int(r.get("generated_tokens") or 0) for r in records if not r.get("verified")
    )
    tactics = [int(r.get("n_tactics") or 0) for r in records]
    return {
        "n_theorems": n_theorems,
        "samples_per_theorem": samples_per_theorem,
        "candidates": total,
        "verified_candidates": verified,
        "candidate_verified_rate": verified / total if total else 0.0,
        "theorem_rate_mean": sum(k) / (n_theorems * samples_per_theorem) if n_theorems else 0.0,
        "theorem_rate_sum": sum(k),
        "pass_at_n_count": sum(1 for ki in k if ki >= 1),
        "pass_at_n": sum(1 for ki in k if ki >= 1) / n_theorems if n_theorems else 0.0,
        "per_theorem_verified": k,
        "infra_censored": infra,
        "censoring_rate": infra / total if total else 0.0,
        "no_code": no_code,
        "infra_rate": infra / total if total else 0.0,
        "length": {
            "tokens_mean": statistics.fmean(tokens) if tokens else 0.0,
            "tokens_median": statistics.median(tokens) if tokens else 0.0,
            "tokens_p90": _pct(tokens, 0.90),
            "tokens_p95": _pct(tokens, 0.95),
            "tokens_max": max(tokens) if tokens else 0,
            "truncated_rate": sum(1 for r in records if r.get("truncated")) / total if total else 0.0,
            "eos_rate": sum(1 for r in records if r.get("natural_termination")) / total
            if total
            else 0.0,
            "tactics_mean": statistics.fmean(tactics) if tactics else 0.0,
            "successful_tokens_mean": statistics.fmean(solved_lengths) if solved_lengths else 0.0,
            "failed_tokens_mean": statistics.fmean(failed_lengths) if failed_lengths else 0.0,
        },
    }


def evaluate_candidate(
    *, raw_text: str, formal_statement: str, oracle_client: Any, custom_id: str
) -> dict[str, Any]:
    """Extract the proof and verify it (outcome channel only; same semantics as the reward)."""

    pred = extract_proof_from_text(raw_text, formal_statement)
    if pred in S.PRED_SENTINELS:
        return {
            "pred": pred,
            "submitted": False,
            "outcome": NO_CODE,
            "verified": False,
            "infra": False,
            "attempts": [],
            "verify_seconds": 0.0,
            "lean_message": "",
            "n_tactics": 0,
        }
    raw = oracle_client.verify_raw(pred, custom_id=custom_id)
    if raw["classified"].outcome.is_infrastructure:
        raw = RW._infrastructure_recovery(oracle_client, raw, pred=pred, custom_id=custom_id)
    outcome = raw["classified"].outcome
    item = raw.get("item")
    body = item.get("response") if isinstance(item, dict) else None
    infotree = body.get("infotree") if isinstance(body, dict) else None
    try:
        tactics, _stats = O.extract_tactics(infotree)
        n_tactics = len(tactics)
    except Exception:  # noqa: BLE001 - tactic count is a diagnostic only
        n_tactics = 0
    return {
        "pred": pred,
        "submitted": True,
        "outcome": outcome.value,
        "verified": outcome is VerifyOutcome.VERIFIED,
        "infra": outcome.is_infrastructure,
        "attempts": raw.get("attempts") or [],
        "verify_seconds": raw.get("seconds"),
        "lean_message": (raw["classified"].message or "")[:300],
        "n_tactics": n_tactics,
    }


def _model_weights_sha256(model_dir: Path) -> str | None:
    weights = model_dir / "model.safetensors"
    if weights.exists():
        return file_sha256(weights)
    return None


def eval_settings(args: argparse.Namespace, sample: dict[str, Any], n_theorems: int) -> dict[str, Any]:
    return {
        "model_label": args.model_label,
        "model_dir": str(Path(args.model_dir).resolve()),
        "sample_sha256": sample.get("sample_sha256"),
        "theorems": n_theorems,
        "samples_per_theorem": args.samples_per_theorem,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "max_model_len": args.max_model_len,
        "seed_base": args.seed_base,
        "chunk_theorems": args.chunk_theorems,
        "verify_endpoint": args.verify_endpoint,
    }


def run_eval(args: argparse.Namespace) -> int:
    sample_path = ROOT / args.sample
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    theorems = list(sample["theorems"])
    if args.limit > 0:
        theorems = theorems[: args.limit]
    n_theorems = len(theorems)
    out_path = Path(args.out) if args.out else ROOT / f"experiments/results/v5_r001_eval/{args.model_label}.json"
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = out_path.with_suffix(".partial.json")

    model_dir = Path(args.model_dir)
    if not model_dir.is_absolute():
        model_dir = ROOT / model_dir
    if not model_dir.exists():
        print(f"[ERROR] model dir not found: {model_dir}", file=sys.stderr)
        return 2

    settings = eval_settings(args, sample, n_theorems)
    records: list[dict[str, Any]] = []
    completed = 0
    if args.resume and partial_path.exists():
        try:
            state = load_resume_state(partial_path, settings)
        except ResumeError as exc:
            print(f"[ERROR] resume refused: {exc}", file=sys.stderr)
            return 2
        completed = chunk_start_offset(state.processed_theorems, args.chunk_theorems, n_theorems)
        records = state.records
        print(f"[eval] resuming from partial: {completed}/{n_theorems} theorems processed")

    oracle = O.OracleClient(endpoint=args.verify_endpoint)

    from vllm import LLM, SamplingParams

    print(f"[eval] model={args.model_label} dir={model_dir} theorems={n_theorems}")
    llm = LLM(
        model=str(model_dir),
        tokenizer=str(model_dir),
        trust_remote_code=True,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=256,
        max_num_batched_tokens=8192,
        disable_log_stats=True,
    )

    started_all = time.perf_counter()
    for chunk_start in range(0, n_theorems, args.chunk_theorems):
        if chunk_start < completed:
            continue
        chunk = theorems[chunk_start : chunk_start + args.chunk_theorems]
        prompts: list[str] = []
        sampling: list[Any] = []
        slots: list[tuple[dict[str, Any], int, int]] = []
        for theorem in chunk:
            for sample_index in range(args.samples_per_theorem):
                seed = (
                    args.seed_base
                    + int(theorem["theorem_index"]) * SEED_GROUP_SIZE
                    + sample_index
                )
                prompts.append(theorem["prompt"])
                sampling.append(
                    SamplingParams(
                        temperature=args.temperature,
                        top_p=args.top_p,
                        max_tokens=args.max_new_tokens,
                        n=1,
                        seed=seed,
                    )
                )
                slots.append((theorem, sample_index, seed))
        gen_started = time.perf_counter()
        outputs = llm.generate(prompts, sampling)
        gen_seconds = time.perf_counter() - gen_started
        per_candidate_seconds = round(gen_seconds / len(prompts), 3)

        for output, (theorem, sample_index, seed) in zip(outputs, slots):
            completion = output.outputs[0]
            raw_text = completion.text
            record = {
                "theorem_index": int(theorem["theorem_index"]),
                "sample_index": sample_index,
                "statement_id": theorem["statement_id"],
                "component_id": theorem["component_id"],
                "sampling_seed": seed,
                "prompt_tokens": len(output.prompt_token_ids),
                "generated_tokens": len(completion.token_ids),
                "natural_termination": completion.finish_reason != "length",
                "truncated": completion.finish_reason == "length",
                "raw_output": raw_text,
            }
            custom_id = f"v5r001-eval-{theorem['theorem_index']}-{sample_index}"
            try:
                scored = evaluate_candidate(
                    raw_text=raw_text,
                    formal_statement=theorem["formal_statement"],
                    oracle_client=oracle,
                    custom_id=custom_id,
                )
            except Exception as exc:  # noqa: BLE001 - surface as an infra-censored record
                scored = {
                    "pred": "",
                    "submitted": False,
                    "outcome": VerifyOutcome.UNRESOLVED_INFRA_ERROR.value,
                    "verified": False,
                    "infra": True,
                    "attempts": [],
                    "verify_seconds": None,
                    "lean_message": f"evaluate_candidate raised: {type(exc).__name__}: {exc}"[:300],
                    "n_tactics": 0,
                }
            record.update(scored)
            record["generation_seconds"] = per_candidate_seconds
            records.append(record)

        processed = len(records) // args.samples_per_theorem
        partial_path.write_text(
            json.dumps(
                {"settings": settings, "processed_theorems": processed, "records": records},
                ensure_ascii=False,
                default=str,
            )
            + "\n",
            encoding="utf-8",
        )
        progress = summarize_records(
            records, n_theorems=n_theorems, samples_per_theorem=args.samples_per_theorem
        )
        print(
            f"[eval] {processed}/{n_theorems} theorems, verified={progress['verified_candidates']}, "
            f"pass@n={progress['pass_at_n_count']}/{n_theorems}, infra={progress['infra_censored']}, "
            f"elapsed={time.perf_counter() - started_all:.0f}s",
            flush=True,
        )

    summary = summarize_records(
        records, n_theorems=n_theorems, samples_per_theorem=args.samples_per_theorem
    )
    payload = {
        "artifact_type": "v5_r001_eval",
        "stage": "V5-R001-H1-EVAL",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": {
            "label": args.model_label,
            "id": args.model_id or args.model_label,
            "dir": str(model_dir),
            "weights_sha256": _model_weights_sha256(model_dir),
        },
        "sample": {
            "path": args.sample,
            "file_sha256": file_sha256(sample_path),
            "sample_sha256": sample.get("sample_sha256"),
            "n": sample.get("n"),
        },
        "settings": settings,
        "summary": summary,
        "seconds": round(time.perf_counter() - started_all, 1),
        "records": records,
    }
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    partial_path.unlink(missing_ok=True)
    print(json.dumps({"out": str(out_path), "summary": {k: v for k, v in summary.items() if k != "per_theorem_verified"}}, sort_keys=True))
    return 0


def run_export(args: argparse.Namespace) -> int:
    import p3c_export_checkpoint as V1

    base_model = ROOT / args.base_model
    checkpoint_dir = ROOT / args.checkpoint_dir
    output_dir = ROOT / args.out_dir
    entry = V1.export_one(base_model, checkpoint_dir, output_dir)
    print(json.dumps(entry, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="V5-R001 H1 holdout evaluation driver")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="evaluate one model directory on the frozen H1 sample")
    run.add_argument("--model-label", required=True)
    run.add_argument("--model-dir", required=True)
    run.add_argument("--model-id", default="")
    run.add_argument("--sample", default=SAMPLE_DEFAULT)
    run.add_argument("--out", default="")
    run.add_argument("--limit", type=int, default=0)
    run.add_argument("--samples-per-theorem", type=int, default=SAMPLES_PER_THEOREM)
    run.add_argument("--temperature", type=float, default=TEMPERATURE)
    run.add_argument("--top-p", type=float, default=TOP_P)
    run.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    run.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN)
    run.add_argument("--chunk-theorems", type=int, default=8)
    run.add_argument("--seed-base", type=int, default=SEED_BASE)
    run.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    run.add_argument("--verify-endpoint", default=S.ORACLE_INFRA["endpoint"])
    run.add_argument("--resume", action="store_true")

    export = sub.add_parser("export", help="export an FSDP actor checkpoint to a HF model dir")
    export.add_argument("--checkpoint-dir", required=True, help=".../global_step_N/actor")
    export.add_argument("--out-dir", required=True)
    export.add_argument("--base-model", default="models/weights/kimina_distill_0_6b")

    args = parser.parse_args(argv)
    if args.command == "run":
        return run_eval(args)
    return run_export(args)


if __name__ == "__main__":
    raise SystemExit(main())
