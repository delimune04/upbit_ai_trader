from __future__ import annotations

from itertools import pairwise

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


class ModelHealthMetrics:
    """Model health metrics used by the dashboard and scheduled reports."""

    @staticmethod
    def rolling_winrate(trades_df: pd.DataFrame, window: int = 50):
        """Return rolling win rate and a normal-approximation confidence band."""

        wins = (trades_df["pnl"] > 0).astype(int)
        rolling = wins.rolling(window).mean()
        se = np.sqrt((rolling * (1 - rolling)) / window)
        return rolling, rolling - 1.96 * se, rolling + 1.96 * se

    @staticmethod
    def calibration(predictions_df: pd.DataFrame) -> pd.DataFrame:
        """Bucket confidence and compare expected confidence to realized accuracy."""

        bins = np.linspace(0.5, 1.0, 11)
        results = []
        for lo, hi in pairwise(bins):
            mask = (predictions_df["confidence"] >= lo) & (predictions_df["confidence"] < hi)
            if mask.sum() > 5:
                results.append(
                    {
                        "bin": (lo + hi) / 2,
                        "actual": predictions_df.loc[mask, "correct"].mean(),
                        "expected": (lo + hi) / 2,
                        "n": int(mask.sum()),
                    }
                )
        return pd.DataFrame(results)

    @staticmethod
    def drift_score(features_recent: pd.DataFrame, features_baseline: pd.DataFrame) -> pd.DataFrame:
        """Return feature-level KS statistics and p-values."""

        scores = {}
        for col in features_recent.columns:
            if col not in features_baseline.columns:
                continue
            stat, p = ks_2samp(features_recent[col].dropna(), features_baseline[col].dropna())
            scores[col] = {"ks_stat": stat, "p_value": p, "drifted": p < 0.01}
        return pd.DataFrame(scores).T
