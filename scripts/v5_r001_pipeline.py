#!/usr/bin/env python3
"""V5-R001 post-training pipeline: export -> evaluate H1 -> analyze (unattended).

Runs as a `systemd --user` unit (`v5-r001-eval.service`, Started after the formal training
unit; `ManagedOOMPreference=omit`). Steps:

1. wait until the four formal runs (control/treatment x seed1/seed2) are SUCCESS in
   `runs/v5_r001_formal/<run-id>/run.json` (abort if `status.json` records a stop or a run
   failed);
2. export the seed-2 final checkpoints (`global_step_40/actor`) to HF model dirs;
3. evaluate the frozen H1 sample (`v5_r001_h1_sample.json`, N=192, n=8) with
   `v5_r001_eval.py run` in the order control-seed1 -> treatment-seed1 -> control-seed2 ->
   treatment-seed2 -> theta0 (resumable via `.partial.json`);
4. run `v5_r001_analyze.py` whenever a complete seed pair exists and once more at the end;
5. keep `runs/v5_r001_formal/eval/pipeline_status.json` and `SUMMARY.md` up to date.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "v5_r001_formal"
EVAL = RUNS / "eval"
EXPORTS = RUNS / "exports"
SAMPLE = ROOT / "experiments/manifests/v5/v5_r001_h1_sample.json"
PYTHON = str(ROOT / ".venv" / "bin" / "python")
THETA0_DIR = ROOT / "models/weights/kimina_distill_0_6b"

SEED_RUNS = ("control-seed1", "treatment-seed1", "control-seed2", "treatment-seed2")
EVAL_ORDER = ("control-seed1", "treatment-seed1", "control-seed2", "treatment-seed2", "theta0")
N_THEOREMS = 192
SAMPLES_PER_THEOREM = 8
MAX_WAIT_HOURS = 36


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - best-effort status reader
        return None


def write_status(status: dict[str, Any]) -> None:
    EVAL.mkdir(parents=True, exist_ok=True)
    payload = {**status, "updated_at": now()}
    (EVAL / "pipeline_status.json").write_text(json.dumps(payload, indent=1, default=str) + "\n")


def training_state() -> dict[str, str | None]:
    outcomes: dict[str, str | None] = {}
    for run_id in SEED_RUNS:
        record = read_json(RUNS / run_id / "run.json")
        outcomes[run_id] = (record or {}).get("outcome")
    return outcomes


def wait_for_training(max_hours: float = MAX_WAIT_HOURS) -> bool:
    started = time.time()
    while time.time() - started < max_hours * 3600:
        outcomes = training_state()
        if all(outcomes.get(run_id) == "SUCCESS" for run_id in SEED_RUNS):
            return True
        failed = {k: v for k, v in outcomes.items() if v and v != "SUCCESS"}
        if failed:
            print(f"[pipeline] training run not SUCCESS: {failed}", flush=True)
            return False
        status = read_json(RUNS / "status.json") or {}
        if status.get("stopped"):
            print(f"[pipeline] training stopped: {status.get('stopped')}", flush=True)
            return False
        time.sleep(30)
    print("[pipeline] gave up waiting for training", flush=True)
    return False


def run_logged(cmd: list[str], log_path: Path, timeout: int | None = None) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n[{now()}] $ {' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.run(
            cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=False
        )
    return proc.returncode


def export_dir(label: str) -> Path:
    return EXPORTS / f"{label}-step40"


def eval_path(label: str) -> Path:
    return EVAL / f"{label}.json"


def eval_complete(label: str) -> bool:
    payload = read_json(eval_path(label))
    summary = (payload or {}).get("summary") or {}
    return int(summary.get("candidates") or 0) == N_THEOREMS * SAMPLES_PER_THEOREM


def ensure_export(run_id: str) -> bool:
    out = export_dir(run_id)
    if (out / "model.safetensors").exists():
        return True
    checkpoint = ROOT / "checkpoints/v5-r001-formal" / run_id / "global_step_40" / "actor"
    rc = run_logged(
        [
            PYTHON,
            "scripts/v5_r001_eval.py",
            "export",
            "--checkpoint-dir",
            str(checkpoint),
            "--out-dir",
            str(out),
        ],
        EVAL / "logs" / f"export-{run_id}.log",
    )
    return rc == 0 and (out / "model.safetensors").exists()


def ensure_eval(label: str, model_dir: Path) -> bool:
    if eval_complete(label):
        return True
    cmd = [
        PYTHON,
        "scripts/v5_r001_eval.py",
        "run",
        "--model-label",
        label,
        "--model-dir",
        str(model_dir),
        "--model-id",
        label,
        "--sample",
        str(SAMPLE),
        "--out",
        str(eval_path(label)),
        "--resume",
    ]
    rc = run_logged(cmd, EVAL / "logs" / f"eval-{label}.log")
    return rc == 0 and eval_complete(label)


def completed_seed_pairs() -> list[int]:
    pairs: list[int] = []
    for seed in (1, 2):
        if eval_complete(f"control-seed{seed}") and eval_complete(f"treatment-seed{seed}"):
            pairs.append(seed)
    return pairs


def run_analyzer() -> int:
    labels = [
        label
        for label in ("theta0", "control-seed1", "treatment-seed1", "control-seed2", "treatment-seed2")
        if eval_complete(label)
    ]
    if not completed_seed_pairs():
        return 1
    args = [PYTHON, "scripts/v5_r001_analyze.py", "--sample", str(SAMPLE)]
    for label in labels:
        args += ["--eval", f"{label}={eval_path(label)}"]
    for run_id in SEED_RUNS:
        log_path = RUNS / run_id / "train.log"
        if log_path.exists():
            args += ["--train-log", f"{run_id}={log_path}"]
    args += ["--out", str(EVAL / "V5-R001_results.json")]
    return run_logged(args, EVAL / "logs" / "analyze.log")


def write_summary(status: dict[str, Any]) -> None:
    lines: list[str] = ["# V5-R001 pipeline summary", "", f"updated: {now()}", ""]
    lines.append(f"**phase**: `{status.get('phase')}`")
    if status.get("current"):
        lines.append(f"**current**: `{status['current']}`")
    if status.get("stopped"):
        lines.append(f"**stopped**: {status['stopped']}")
    lines.append("")
    lines.append("## Training runs")
    outcomes = training_state()
    for run_id in SEED_RUNS:
        record = read_json(RUNS / run_id / "run.json") or {}
        lines.append(
            f"- `{run_id}`: outcome={outcomes.get(run_id)} steps={record.get('steps')} "
            f"last_step={record.get('last_step')} seconds={record.get('seconds')} "
            f"peak_vram_mib={record.get('peak_vram_mib')}"
        )
    lines.append("")
    lines.append("## H1 evaluation (N=192 x n=8)")
    lines.append("| model | candidates | verified | cand_rate | pass@8 | censored |")
    lines.append("|---|---|---|---|---|---|")
    for label in EVAL_ORDER:
        payload = read_json(eval_path(label))
        if not payload:
            lines.append(f"| {label} | - | - | - | - | - |")
            continue
        s = payload.get("summary", {})
        lines.append(
            f"| {label} | {s.get('candidates')} | {s.get('verified_candidates')} | "
            f"{float(s.get('candidate_verified_rate') or 0):.4f} | {s.get('pass_at_n_count')}/"
            f"{s.get('n_theorems')} | {s.get('infra_censored')} |"
        )
    lines.append("")
    results = read_json(EVAL / "V5-R001_results.json")
    if results:
        lines.append("## Canonical analysis (partial if a seed pair is missing)")
        lines.append(f"- seeds: {results.get('primary_endpoint', {}).get('seeds')}")
        pooled = results.get("primary_endpoint", {}).get("pooled", {})
        cont = pooled.get("continuous", {})
        binary = pooled.get("binary_pass_at_n", {})
        lines.append(
            f"- pooled continuous: delta_rate={cont.get('mean_delta_rate'):.4f} "
            f"CI=[{cont.get('ci_low'):.4f}, {cont.get('ci_high'):.4f}] "
            f"sign_flip_p={cont.get('sign_flip_p'):.4g}"
            if cont
            else "- pooled continuous: -"
        )
        lines.append(
            f"- pooled pass@8 McNemar: n_favor={binary.get('n_favor')} "
            f"n_against={binary.get('n_against')} p={binary.get('p_one_sided'):.4g}"
            if binary
            else "- pooled pass@8: -"
        )
        for seed_key, entry in (results.get("primary_endpoint", {}).get("per_seed") or {}).items():
            c = entry.get("continuous", {})
            b = entry.get("binary_pass_at_n", {})
            lines.append(
                f"- {seed_key}: delta_rate={c.get('mean_delta_rate'):.4f} "
                f"CI=[{c.get('ci_low'):.4f}, {c.get('ci_high'):.4f}] "
                f"sign_flip_p={c.get('sign_flip_p'):.4g}; pass@8 favor={b.get('n_favor')} "
                f"against={b.get('n_against')} p={b.get('p_one_sided'):.4g}"
            )
        lines.append(
            f"- taxonomy: {results.get('taxonomy', {}).get('classification')} "
            f"(practical_gate_frozen={results.get('taxonomy', {}).get('practical_gate_frozen')})"
        )
        lines.append("")
    (EVAL / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    EVAL.mkdir(parents=True, exist_ok=True)
    status: dict[str, Any] = {"phase": "waiting_training"}
    write_status(status)
    write_summary(status)
    print(f"[{now()}] pipeline: waiting for training to finish", flush=True)
    if not wait_for_training():
        status["phase"] = "blocked_training"
        status["training"] = training_state()
        write_status(status)
        write_summary(status)
        return 1
    print(f"[{now()}] pipeline: training complete (4 SUCCESS runs); exporting seed-2 finals", flush=True)
    status["phase"] = "exporting"
    status["training"] = training_state()
    for run_id in ("control-seed2", "treatment-seed2"):
        write_status(status)
        if not ensure_export(run_id):
            status["phase"] = "blocked_export"
            status["failed"] = run_id
            write_status(status)
            write_summary(status)
            return 1
    print(f"[{now()}] pipeline: exports ready; evaluating", flush=True)
    status["phase"] = "evaluating"
    status["evals_done"] = []
    for label in EVAL_ORDER:
        model_dir = THETA0_DIR if label == "theta0" else export_dir(label)
        status["current"] = label
        write_status(status)
        write_summary(status)
        print(f"[{now()}] pipeline: evaluating {label} from {model_dir}", flush=True)
        if not ensure_eval(label, model_dir):
            status["phase"] = "blocked_eval"
            status["failed"] = label
            status.pop("current", None)
            write_status(status)
            write_summary(status)
            return 1
        status["evals_done"].append(label)
        if completed_seed_pairs():
            status["analysis_rc"] = run_analyzer()
        write_status(status)
        write_summary(status)
        print(
            f"[{now()}] pipeline: {label} done; pairs={completed_seed_pairs()} "
            f"analysis_rc={status.get('analysis_rc')}",
            flush=True,
        )
    status["phase"] = "done"
    status.pop("current", None)
    write_status(status)
    write_summary(status)
    print(f"[{now()}] pipeline: done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
