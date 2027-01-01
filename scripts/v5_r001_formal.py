#!/usr/bin/env python3
"""V5-R001 formal training runner (overnight run, owner-authorized 2026-12-30).

Formal stack = the S1/S2/S3 stack (``v5_r001_smoke.base_overrides``) with the formal
settings of ``docs/v5/V5-R001_formal_plan.md``:

* ``actor_rollout_ref.rollout.n=8`` -> 32 sequences/step (``data.train_batch_size=4``);
* memory knobs incl. ``actor_rollout_ref.rollout.gpu_memory_utilization=0.60`` (S1 attempt 2);
* per-run checkpoint grid (``trainer.save_freq``) under ``checkpoints/v5-r001-formal/<run-id>/``;
* paired seed = ``+data.seed`` with ``data.shuffle=True`` (the only configurable seed in this
  pinned build; the FSDP rollout engine seed is fixed at 0 - see
  ``experiments/manifests/m1_seed_replication.yaml`` ``seed_knobs``);
* oracle request archive per run; ``trainer.resume_mode=disable`` (each run from theta0).

Stages:
  preflight   one 1-step n=8 run, no checkpoint (memory/time sanity; consumed prompts only)
  all         the four formal runs sequentially: (control,1) (treatment,1) (control,2) (treatment,2)
  status      re-print the status of runs/v5_r001_formal

Artifacts under ``runs/v5_r001_formal/<run-id>/`` (train.log, run.json, oracle_archive/);
``runs/v5_r001_formal/status.json`` is rewritten after every state change.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "scripts", ROOT / "src", ROOT / "third_party/kimina-prover-rl/recipe/kimina_prover_rl"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import v5_r001_smoke as smoke

OUT_ROOT = ROOT / "runs" / "v5_r001_formal"
CKPT_ROOT = ROOT / "checkpoints" / "v5-r001-formal"
FORMAL_UTIL = "0.60"
RUN_SCHEDULE: tuple[tuple[str, int], ...] = (
    ("control", 1),
    ("treatment", 1),
    ("control", 2),
    ("treatment", 2),
)


def _replace(overrides: list[str], key: str, value: str) -> list[str]:
    prefix = f"{key}="
    out = [item for item in overrides if not item.startswith(prefix) and not item.startswith("+" + prefix)]
    out.append(f"{key}={value}")
    return out


def formal_overrides(
    *, arm: str, seed: int, steps: int, save_freq: int, run_id: str, resume: bool = False
) -> list[str]:
    overrides = smoke.base_overrides(
        arm=arm,
        steps=steps,
        rollout_dir=None,
        knobs={"actor_rollout_ref.rollout.gpu_memory_utilization": FORMAL_UTIL},
    )
    overrides = _replace(overrides, "actor_rollout_ref.rollout.n", "8")
    overrides = _replace(overrides, "data.shuffle", "True")
    overrides = _replace(overrides, "trainer.project_name", "v5-r001-formal")
    overrides = _replace(overrides, "trainer.experiment_name", run_id)
    overrides = _replace(overrides, "trainer.save_freq", str(save_freq))
    overrides += [
        f"+data.seed={seed}",
        f"trainer.default_local_dir={CKPT_ROOT / run_id}",
        f"trainer.resume_mode={'auto' if resume else 'disable'}",
    ]
    return overrides


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def run_record_path(run_id: str) -> Path:
    return OUT_ROOT / run_id / "run.json"


def run_one(
    *,
    arm: str,
    seed: int,
    steps: int,
    save_freq: int,
    run_id: str,
    timeout_s: int | None,
    resume: bool = False,
) -> dict[str, Any]:
    started_at = _now()
    log_path = OUT_ROOT / run_id / "train.log"
    archive_dir = OUT_ROOT / run_id / "oracle_archive"
    overrides = formal_overrides(
        arm=arm, seed=seed, steps=steps, save_freq=save_freq, run_id=run_id, resume=resume
    )
    result = smoke.run_trainer(
        overrides=overrides,
        log_path=log_path,
        archive_dir=archive_dir,
        timeout_s=timeout_s,
    )
    metrics = result["metrics"]
    r001 = result["r001"]
    if result["oom"]:
        outcome = "FAILED_OOM"
    elif result["timed_out"]:
        outcome = "TIMEOUT"
    elif result["returncode"] != 0:
        outcome = "FAILED"
    elif not metrics or int(metrics[-1].get("step", 0)) < steps:
        outcome = "INCOMPLETE"
    else:
        outcome = "SUCCESS"
    ckpt_root = CKPT_ROOT / run_id
    checkpoints = sorted(str(p.name) for p in ckpt_root.glob("global_step_*")) if ckpt_root.exists() else []
    archive_files = sorted(str(p) for p in archive_dir.glob("*.jsonl")) if archive_dir.exists() else []
    archive_records = 0
    for path in archive_dir.glob("*.jsonl") if archive_dir.exists() else []:
        with path.open(encoding="utf-8") as handle:
            archive_records += sum(1 for line in handle if line.strip())
    record = {
        "run_id": run_id,
        "arm": arm,
        "lambda": smoke.ARM_LAMBDA[arm],
        "seed": seed,
        "steps": steps,
        "save_freq": save_freq,
        "resumed_from_checkpoint": resume,
        "started_at": started_at,
        "finished_at": _now(),
        "outcome": outcome,
        "returncode": result["returncode"],
        "timed_out": result["timed_out"],
        "oom": result["oom"],
        "seconds": result["seconds"],
        "seconds_per_step": round(result["seconds"] / steps, 1) if steps else None,
        "peak_vram_mib": result["peak_vram_mib"],
        "log": str(log_path),
        "log_sha256": result["log_sha256"],
        "metrics_count": len(metrics),
        "last_step": int(metrics[-1]["step"]) if metrics else None,
        "metrics_final": metrics[-1] if metrics else None,
        "stats": r001.get("R001_STATS", []),
        "reward_summaries": r001.get("R001_REWARD", []),
        "selfcheck": r001.get("R001_SELFCHECK", []),
        "mem": r001.get("R001_MEM", []),
        "checkpoints": checkpoints,
        "archive_dir": str(archive_dir),
        "archive_records": archive_records,
        "archive_files": archive_files,
        "overrides": overrides,
    }
    record_path = run_record_path(run_id)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return record


def update_status(payload: dict[str, Any]) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    path = OUT_ROOT / "status.json"
    payload = {**payload, "updated_at": _now()}
    path.write_text(json.dumps(payload, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")


def stage_preflight(timeout_s: int | None) -> dict[str, Any]:
    run_id = "preflight-n8"
    record = run_one(
        arm="control", seed=1, steps=1, save_freq=-1, run_id=run_id, timeout_s=timeout_s or 1800
    )
    update_status({"stage": "preflight", "runs": {run_id: {k: record[k] for k in ("outcome", "seconds", "peak_vram_mib", "returncode", "oom")}}})
    return record


def stage_all(steps: int, save_freq: int, timeout_s: int | None) -> dict[str, Any]:
    started_at = _now()
    runs: dict[str, Any] = {}
    stopped = None
    for arm, seed in RUN_SCHEDULE:
        run_id = f"{arm}-seed{seed}"
        existing = run_record_path(run_id)
        if existing.exists():
            prev = json.loads(existing.read_text(encoding="utf-8"))
            if prev.get("outcome") == "SUCCESS":
                runs[run_id] = prev
                continue
        leftovers = smoke.leftover_gpu_processes()
        if leftovers:
            stopped = f"leftover GPU processes before {run_id}: {leftovers}"
            update_status({"stage": "all", "steps": steps, "save_freq": save_freq, "started_at": started_at, "runs": runs, "stopped": stopped})
            break
        update_status({"stage": "all", "steps": steps, "save_freq": save_freq, "started_at": started_at, "runs": runs, "current": run_id})
        record = run_one(
            arm=arm,
            seed=seed,
            steps=steps,
            save_freq=save_freq,
            run_id=run_id,
            timeout_s=timeout_s or (steps * 300 + 1800),
        )
        runs[run_id] = record
        update_status({"stage": "all", "steps": steps, "save_freq": save_freq, "started_at": started_at, "runs": runs})
        if record["outcome"] != "SUCCESS":
            stopped = f"{run_id} ended with {record['outcome']}"
            update_status({"stage": "all", "steps": steps, "save_freq": save_freq, "started_at": started_at, "runs": runs, "stopped": stopped})
            break
    update_status({"stage": "all", "steps": steps, "save_freq": save_freq, "started_at": started_at, "finished_at": _now(), "runs": runs, "stopped": stopped})
    return {"runs": {k: v.get("outcome") for k, v in runs.items()}, "stopped": stopped}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="V5-R001 formal training runner")
    sub = parser.add_subparsers(dest="stage", required=True)
    p0 = sub.add_parser("preflight")
    p0.add_argument("--timeout-s", type=int, default=None)
    p1 = sub.add_parser("all")
    p1.add_argument("--steps", type=int, default=40)
    p1.add_argument("--save-freq", type=int, default=20)
    p1.add_argument("--timeout-s", type=int, default=None)
    sub.add_parser("status")
    p2 = sub.add_parser("resume")
    p2.add_argument("--arm", choices=("control", "treatment"), required=True)
    p2.add_argument("--seed", type=int, required=True)
    p2.add_argument("--steps", type=int, default=40)
    p2.add_argument("--save-freq", type=int, default=20)
    p2.add_argument("--timeout-s", type=int, default=None)
    args = parser.parse_args(argv)

    if args.stage == "preflight":
        record = stage_preflight(args.timeout_s)
        print(json.dumps({k: record[k] for k in ("outcome", "seconds", "peak_vram_mib", "returncode", "oom")}, sort_keys=True))
        return 0 if record["outcome"] == "SUCCESS" else 1
    if args.stage == "all":
        summary = stage_all(args.steps, args.save_freq, args.timeout_s)
        print(json.dumps(summary, sort_keys=True))
        return 0 if summary.get("stopped") is None else 1
    if args.stage == "resume":
        run_id = f"{args.arm}-seed{args.seed}"
        status_path = OUT_ROOT / "status.json"
        status: dict[str, Any] = json.loads(status_path.read_text()) if status_path.exists() else {"runs": {}}
        status.pop("stopped", None)
        status["current"] = run_id
        update_status(status)
        record = run_one(
            arm=args.arm,
            seed=args.seed,
            steps=args.steps,
            save_freq=args.save_freq,
            run_id=run_id,
            timeout_s=args.timeout_s or (args.steps * 300 + 1800),
            resume=True,
        )
        status.setdefault("runs", {})[run_id] = record
        status.pop("current", None)
        update_status(status)
        print(json.dumps({k: record[k] for k in ("run_id", "outcome", "seconds", "peak_vram_mib", "metrics_count")}, sort_keys=True))
        return 0 if record["outcome"] == "SUCCESS" else 1
    status_path = OUT_ROOT / "status.json"
    print(status_path.read_text(encoding="utf-8") if status_path.exists() else "no status yet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
