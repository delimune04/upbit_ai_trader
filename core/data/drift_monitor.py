from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from scipy.stats import ks_2samp


@dataclass(frozen=True)
class DriftResult:
    """Feature-level KS drift summary."""

    drifted: bool
    p_value_min: float
    ks_stat_mean: float
    table: pd.DataFrame


class KSDriftMonitor:
    """Detect feature distribution shift against a baseline training sample."""

    def __init__(self, p_value_threshold: float = 0.01) -> None:
        self.p_value_threshold = p_value_threshold

    def compare(self, recent: pd.DataFrame, baseline: pd.DataFrame) -> DriftResult:
        """Run two-sample KS tests for every shared numeric feature."""

        shared = [col for col in recent.columns if col in baseline.columns]
        rows = {}
        for col in shared:
            recent_col = recent[col].dropna().to_numpy(dtype=float)
            base_col = baseline[col].dropna().to_numpy(dtype=float)
            if len(recent_col) < 5 or len(base_col) < 5:
                continue
            stat, p_value = ks_2samp(recent_col, base_col)
            rows[col] = {
                "ks_stat": float(stat),
                "p_value": float(p_value),
                "drifted": bool(p_value < self.p_value_threshold),
            }

        table = pd.DataFrame(rows).T
        if table.empty:
            return DriftResult(False, 1.0, 0.0, table)
        return DriftResult(
            drifted=bool(table["drifted"].any()),
            p_value_min=float(table["p_value"].min()),
            ks_stat_mean=float(table["ks_stat"].mean()),
            table=table,
        )
