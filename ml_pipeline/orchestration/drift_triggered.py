from __future__ import annotations

from core.data.drift_monitor import DriftResult


def should_trigger_retrain(
    drift: DriftResult, winrate_drop_pct: float, confidence_z: float
) -> bool:
    """Return True when any retraining trigger condition is met."""

    return drift.drifted or winrate_drop_pct <= -10.0 or confidence_z <= -2.0
