#!/usr/bin/env python3
"""V5-R001 canonical analyzer (draft §12/§15): paired capability endpoints + length safety.

Reads the frozen H1 sample manifest and the evaluation artifacts (``v5_r001_eval.py`` outputs
for theta0, control-seed*, treatment-seed*) and writes ONE canonical result artifact.

Endpoints (unit = theorem = family component; never candidate):
  * continuous: s_i(M) = verified_candidates_i(M) / evaluation_n, Delta_rate = mean_i(T - C),
    95 % family-component bootstrap CI, exact paired sign-flip p, win/tie/loss;
  * binary: pass@n solved_i = [k_i >= 1], one-sided exact McNemar on discordant theorems.
Reported per seed pair (control-seed{k} vs treatment-seed{k}) and pooled across seed pairs
(theorem-level means over seeds; pooled binary over the (theorem, seed) pairs).

The practical threshold is NOT frozen (owner decision): ``--practical-gate`` defaults to None
and the taxonomy classification is then reported as ``UNFROZEN_THRESHOLD`` together with all
numbers needed to apply a gate. The evaluation stays blind to the process channel.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "scripts", ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from v5_r001_power_v2 import sign_flip_exact_p

from tinylean_rl.evaluation.p3c_stats import cluster_bootstrap, win_tie_loss
from tinylean_rl.evaluation.v4_stats import mcnemar_exact_greater

SAMPLE_DEFAULT = "experiments/manifests/v5/v5_r001_h1_sample.json"
OUT_DEFAULT = "experiments/manifests/v5/V5-R001_results.json"
BOOTSTRAP_REPS = 10000
BOOTSTRAP_SEED = 20260917
BOOTSTRAP_LEVEL = 0.95
ALPHA = 0.05
BASELINE_LABEL = "theta0"
ARM_SEED_RE = re.compile(r"^(control|treatment)-seed(\d+)$")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# --------------------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------------------


def parse_eval_args(items: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in items:
        label, sep, path = item.partition("=")
        if not sep or not label or not path:
            raise SystemExit(f"--eval expects LABEL=PATH, got {item!r}")
        out[label] = Path(path)
    return out


def load_models(eval_paths: dict[str, Path]) -> dict[str, dict[str, Any]]:
    models: dict[str, dict[str, Any]] = {}
    for label, path in eval_paths.items():
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = payload.get("records")
        if not isinstance(records, list) or not records:
            raise SystemExit(f"eval artifact has no records: {path}")
        summary = payload.get("summary") or {}
        models[label] = {
            "path": str(path),
            "file_sha256": file_sha256(path),
            "sample_sha256": (payload.get("sample") or {}).get("sample_sha256"),
            "model": payload.get("model") or {},
            "settings": payload.get("settings") or {},
            "summary": summary,
            "records": records,
            "n_theorems": int(summary.get("n_theorems") or 0),
            "samples_per_theorem": int(summary.get("samples_per_theorem") or 0),
        }
    return models


def verified_counts(records: list[dict[str, Any]], n_theorems: int, samples: int) -> list[int]:
    counts = [0] * n_theorems
    seen = [0] * n_theorems
    for record in records:
        index = int(record["theorem_index"])
        if not 0 <= index < n_theorems:
            raise ValueError(f"theorem_index out of range: {index}")
        seen[index] += 1
        counts[index] += 1 if record.get("verified") else 0
    if any(value != samples for value in seen):
        raise ValueError(f"incomplete evaluation: per-theorem sample counts {sorted(set(seen))}")
    return counts


# --------------------------------------------------------------------------------------
# paired endpoints
# --------------------------------------------------------------------------------------


def paired_seed_analysis(
    k_control: list[int],
    k_treatment: list[int],
    component_ids: list[str],
    *,
    evaluation_n: int,
    n_resamples: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
    level: float = BOOTSTRAP_LEVEL,
) -> dict[str, Any]:
    """One seed pair (control-seed{k} vs treatment-seed{k}), paired by theorem."""

    deltas = [(t - c) / evaluation_n for c, t in zip(k_control, k_treatment)]
    clusters: dict[str, list[float]] = defaultdict(list)
    for delta, component in zip(deltas, component_ids):
        clusters[component].append(delta)
    ci = cluster_bootstrap(
        list(clusters.values()), n_resamples=n_resamples, seed=seed, alpha=1.0 - level
    )
    diff_counts = np.array([t - c for c, t in zip(k_control, k_treatment)], dtype=int)
    signflip_p = sign_flip_exact_p(diff_counts, evaluation_n)
    solved_c = [k >= 1 for k in k_control]
    solved_t = [k >= 1 for k in k_treatment]
    n_favor = sum(1 for c, t in zip(solved_c, solved_t) if t and not c)
    n_against = sum(1 for c, t in zip(solved_c, solved_t) if c and not t)
    return {
        "theorems": len(k_control),
        "continuous": {
            "mean_delta_rate": sum(deltas) / len(deltas),
            "ci_low": ci["ci_low"],
            "ci_high": ci["ci_high"],
            "sign_flip_p": signflip_p,
            "n_clusters": ci["n_clusters"],
            "bootstrap": {"n_resamples": n_resamples, "seed": seed, "level": level},
            "win_tie_loss": win_tie_loss(k_control, k_treatment),
            "control_rate": sum(k_control) / (len(k_control) * evaluation_n),
            "treatment_rate": sum(k_treatment) / (len(k_treatment) * evaluation_n),
        },
        "binary_pass_at_n": {
            "control_solved": sum(solved_c),
            "treatment_solved": sum(solved_t),
            "n_favor": n_favor,
            "n_against": n_against,
            "discordant_pairs": n_favor + n_against,
            "p_one_sided": mcnemar_exact_greater(n_against, n_favor),
        },
    }


def pooled_analysis(
    per_seed_controls: list[list[int]],
    per_seed_treatments: list[list[int]],
    component_ids: list[str],
    *,
    evaluation_n: int,
    n_resamples: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
    level: float = BOOTSTRAP_LEVEL,
) -> dict[str, Any]:
    """Pooled over seed pairs: theorem-level mean rates across seeds."""

    n_seeds = len(per_seed_controls)
    if n_seeds == 0 or len(per_seed_treatments) != n_seeds:
        raise ValueError("paired seed lists must be non-empty and equal length")
    n_theorems = len(component_ids)
    deltas = []
    total_diff = np.zeros(n_theorems, dtype=int)
    for i in range(n_theorems):
        c_mean = sum(per_seed_controls[s][i] for s in range(n_seeds)) / n_seeds
        t_mean = sum(per_seed_treatments[s][i] for s in range(n_seeds)) / n_seeds
        deltas.append((t_mean - c_mean) / evaluation_n)
        total_diff[i] = sum(per_seed_treatments[s][i] - per_seed_controls[s][i] for s in range(n_seeds))
    clusters: dict[str, list[float]] = defaultdict(list)
    for delta, component in zip(deltas, component_ids):
        clusters[component].append(delta)
    ci = cluster_bootstrap(
        list(clusters.values()), n_resamples=n_resamples, seed=seed, alpha=1.0 - level
    )
    signflip_p = sign_flip_exact_p(total_diff, evaluation_n * n_seeds)
    solved_pairs = [
        (per_seed_controls[s][i] >= 1, per_seed_treatments[s][i] >= 1)
        for s in range(n_seeds)
        for i in range(n_theorems)
    ]
    n_favor = sum(1 for c, t in solved_pairs if t and not c)
    n_against = sum(1 for c, t in solved_pairs if c and not t)
    return {
        "seed_pairs": n_seeds,
        "continuous": {
            "mean_delta_rate": sum(deltas) / len(deltas),
            "ci_low": ci["ci_low"],
            "ci_high": ci["ci_high"],
            "sign_flip_p": signflip_p,
            "n_clusters": ci["n_clusters"],
            "bootstrap": {"n_resamples": n_resamples, "seed": seed, "level": level},
        },
        "binary_pass_at_n": {
            "pairs": len(solved_pairs),
            "n_favor": n_favor,
            "n_against": n_against,
            "discordant_pairs": n_favor + n_against,
            "p_one_sided": mcnemar_exact_greater(n_against, n_favor),
        },
    }


# --------------------------------------------------------------------------------------
# length safety + taxonomy
# --------------------------------------------------------------------------------------


def arm_length_contrast(
    control_summaries: list[dict[str, Any]], treatment_summaries: list[dict[str, Any]]
) -> dict[str, float]:
    out: dict[str, float] = {}
    for key in ("tokens_mean", "tokens_p95", "truncated_rate", "eos_rate", "tactics_mean"):
        control = sum(s["length"][key] for s in control_summaries) / len(control_summaries)
        treatment = sum(s["length"][key] for s in treatment_summaries) / len(treatment_summaries)
        out[key] = round(treatment - control, 4)
    return out


def classify(
    *,
    practical_gate: float | None,
    delta_rate: float,
    ci_low: float,
    sign_flip_p: float,
    mechanism_changed: bool,
    inconclusive_reasons: list[str],
) -> str:
    """Frozen taxonomy names; thresholds are an owner freeze decision."""

    if inconclusive_reasons:
        return "D_INCONCLUSIVE"
    if practical_gate is None:
        return "UNFROZEN_THRESHOLD"
    if delta_rate >= practical_gate and ci_low > 0 and sign_flip_p <= ALPHA:
        return "A_CAPABILITY_GO"
    if mechanism_changed:
        return "B_PROCESS_ONLY"
    return "C_NO_METHOD_GAIN"


def analyze(
    *,
    sample_path: Path,
    eval_paths: dict[str, Path],
    practical_gate: float | None = None,
    train_log_paths: dict[str, Path] | None = None,
) -> dict[str, Any]:
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    theorems = sample["theorems"]
    n_theorems = len(theorems)
    component_ids = [theorem["component_id"] for theorem in theorems]
    sample_sha = sample.get("sample_sha256")

    models = load_models(eval_paths)
    for label, model in models.items():
        if model["sample_sha256"] != sample_sha:
            raise SystemExit(f"eval {label} was produced on a different sample: {model['sample_sha256']}")
        if model["n_theorems"] != n_theorems:
            raise SystemExit(f"eval {label} covers {model['n_theorems']} theorems, sample has {n_theorems}")

    seeds = sorted(
        {
            int(match.group(2))
            for label in models
            if (match := ARM_SEED_RE.match(label)) is not None
        }
    )
    if not seeds:
        raise SystemExit("no control-seed*/treatment-seed* eval labels provided")

    per_seed: dict[str, Any] = {}
    controls: list[list[int]] = []
    treatments: list[list[int]] = []
    for seed in seeds:
        control_label = f"control-seed{seed}"
        treatment_label = f"treatment-seed{seed}"
        if control_label not in models or treatment_label not in models:
            raise SystemExit(f"missing eval for seed {seed}: need {control_label} and {treatment_label}")
        control = models[control_label]
        treatment = models[treatment_label]
        evaluation_n = control["samples_per_theorem"]
        if treatment["samples_per_theorem"] != evaluation_n:
            raise SystemExit("samples_per_theorem differs between arms")
        k_control = verified_counts(control["records"], n_theorems, evaluation_n)
        k_treatment = verified_counts(treatment["records"], n_theorems, evaluation_n)
        controls.append(k_control)
        treatments.append(k_treatment)
        per_seed[f"seed{seed}"] = paired_seed_analysis(
            k_control, k_treatment, component_ids, evaluation_n=evaluation_n
        )

    evaluation_n = models[f"control-seed{seeds[0]}"]["samples_per_theorem"]
    pooled = pooled_analysis(controls, treatments, component_ids, evaluation_n=evaluation_n)

    control_summaries = [models[f"control-seed{seed}"]["summary"] for seed in seeds]
    treatment_summaries = [models[f"treatment-seed{seed}"]["summary"] for seed in seeds]
    length_contrast = arm_length_contrast(control_summaries, treatment_summaries)

    mechanism: dict[str, Any] = {}
    if train_log_paths:
        import v5_r001_smoke as smoke

        for label, path in train_log_paths.items():
            text = Path(path).read_text(encoding="utf-8", errors="replace")
            stats = smoke.parse_r001_lines(text).get("R001_STATS", [])
            steps = smoke.parse_step_metrics(text)
            mechanism[label] = {
                "steps": len(steps),
                "credit_tokens_total": sum(int(s.get("credit_tokens", 0)) for s in stats),
                "steps_with_credit": sum(1 for s in stats if int(s.get("credit_tokens", 0)) > 0),
                "online_mappable_tactics_total": sum(
                    int(s.get("online_mappable_tactics", 0)) for s in stats
                ),
                "online_no_code_total": sum(int(s.get("online_no_code", 0)) for s in stats),
                "online_infra_censored_total": sum(
                    int(s.get("online_infra_censored", 0)) for s in stats
                ),
                "score_mean": sum(float(s.get("critic/score/mean", 0.0)) for s in steps)
                / max(1, len(steps)),
                "entropy_mean": sum(float(s.get("actor/entropy", 0.0)) for s in steps)
                / max(1, len(steps)),
                "grad_norm_mean": sum(float(s.get("actor/grad_norm", 0.0)) for s in steps)
                / max(1, len(steps)),
            }
    mechanism_changed = False
    if mechanism:
        control_credit = [
            mechanism[label]["credit_tokens_total"]
            for label in mechanism
            if label.startswith("control-")
        ]
        treatment_credit = [
            mechanism[label]["credit_tokens_total"]
            for label in mechanism
            if label.startswith("treatment-")
        ]
        mechanism_changed = bool(treatment_credit) and sum(treatment_credit) > sum(control_credit)

    inconclusive_reasons: list[str] = []
    for label, model in models.items():
        summary = model["summary"]
        if summary.get("censoring_rate", 0.0) > 0.1:
            inconclusive_reasons.append(f"{label}: censoring_rate {summary['censoring_rate']:.3f}")

    classification = classify(
        practical_gate=practical_gate,
        delta_rate=pooled["continuous"]["mean_delta_rate"],
        ci_low=pooled["continuous"]["ci_low"],
        sign_flip_p=pooled["continuous"]["sign_flip_p"],
        mechanism_changed=mechanism_changed,
        inconclusive_reasons=inconclusive_reasons,
    )

    return {
        "artifact_type": "v5_r001_canonical_analysis",
        "stage": "V5-R001-CANONICAL-ANALYSIS",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sample": {
            "path": str(sample_path),
            "file_sha256": file_sha256(sample_path),
            "sample_sha256": sample_sha,
            "n_theorems": n_theorems,
        },
        "models": {
            label: {
                "path": model["path"],
                "file_sha256": model["file_sha256"],
                "model": model["model"],
                "settings": model["settings"],
                "summary": {k: v for k, v in model["summary"].items() if k != "per_theorem_verified"},
            }
            for label, model in models.items()
        },
        "primary_endpoint": {
            "unit": "theorem (family component); never candidate",
            "evaluation_n": evaluation_n,
            "seeds": seeds,
            "per_seed": per_seed,
            "pooled": pooled,
        },
        "length_safety": {
            "contrast_treatment_minus_control": length_contrast,
            "per_model": {
                label: model["summary"]["length"] for label, model in models.items()
            },
        },
        "mechanism": mechanism,
        "taxonomy": {
            "classification": classification,
            "practical_gate_frozen": practical_gate is not None,
            "practical_gate": practical_gate,
            "alpha": ALPHA,
            "inconclusive_reasons": inconclusive_reasons,
            "mechanism_changed": mechanism_changed,
        },
        "thresholds_frozen": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="V5-R001 canonical analyzer")
    parser.add_argument("--sample", default=SAMPLE_DEFAULT)
    parser.add_argument("--eval", action="append", default=[], required=True, metavar="LABEL=PATH")
    parser.add_argument("--train-log", action="append", default=[], metavar="LABEL=PATH")
    parser.add_argument("--practical-gate", type=float, default=None)
    parser.add_argument("--out", default=OUT_DEFAULT)
    args = parser.parse_args(argv)

    eval_paths = parse_eval_args(args.eval)
    train_paths = parse_eval_args(args.train_log) if args.train_log else None
    payload = analyze(
        sample_path=ROOT / args.sample,
        eval_paths={k: (ROOT / v if not v.is_absolute() else v) for k, v in eval_paths.items()},
        practical_gate=args.practical_gate,
        train_log_paths=(
            {k: (ROOT / v if not v.is_absolute() else v) for k, v in train_paths.items()}
            if train_paths
            else None
        ),
    )
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=1, default=str) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "out": args.out,
                "classification": payload["taxonomy"]["classification"],
                "pooled_continuous": payload["primary_endpoint"]["pooled"]["continuous"],
                "pooled_binary": payload["primary_endpoint"]["pooled"]["binary_pass_at_n"],
                "length_contrast": payload["length_safety"]["contrast_treatment_minus_control"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
