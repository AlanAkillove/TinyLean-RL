"""Formal-runner config pins (V5-R001 overnight launch, 2026-12-30)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "scripts", ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import v5_r001_formal as formal


def test_formal_overrides_lock_the_formal_settings() -> None:
    overrides = formal.formal_overrides(
        arm="treatment", seed=2, steps=40, save_freq=20, run_id="treatment-seed2"
    )
    assert "actor_rollout_ref.rollout.n=8" in overrides
    assert "data.shuffle=True" in overrides
    assert "+data.seed=2" in overrides
    assert "trainer.save_freq=20" in overrides
    assert "trainer.resume_mode=disable" in overrides
    assert "trainer.total_training_steps=40" in overrides
    assert "+algorithm.r001_lambda=1.0" in overrides
    assert "actor_rollout_ref.rollout.gpu_memory_utilization=0.60" in overrides
    assert any(
        item.startswith("trainer.default_local_dir=") and item.endswith("treatment-seed2")
        for item in overrides
    )
    keys = [item.split("=", 1)[0].lstrip("+") for item in overrides]
    assert len(keys) == len(set(keys)), "a key must never be set twice"


def test_control_arm_lambda_is_zero() -> None:
    overrides = formal.formal_overrides(
        arm="control", seed=1, steps=40, save_freq=20, run_id="control-seed1"
    )
    assert "+algorithm.r001_lambda=0.0" in overrides
