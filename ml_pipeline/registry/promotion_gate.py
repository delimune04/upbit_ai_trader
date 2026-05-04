from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PromotionMetrics:
    """Statistical promotion diagnostics."""

    ci_low: float
    ci_high: float
    challenger_sharpe: float
    challenger_max_dd: float


class PromotionGate:
    """Bootstrap OOS gate that promotes only statistically better challengers."""

    def __init__(self, oos_holdout_df: pd.DataFrame, n_bootstrap: int = 1000) -> None:
        self.holdout = oos_holdout_df
        self.n_bootstrap = n_bootstrap

    def should_promote(self, champion, challenger) -> tuple[bool, dict[str, float]]:
        """Return a conservative promotion decision and metrics."""

        champ_returns = self._simulate(champion)
        chall_returns = self._simulate(challenger)
        if len(champ_returns) == 0 or len(chall_returns) == 0:
            return False, {
                "ci_low": 0.0,
                "ci_high": 0.0,
                "challenger_sharpe": 0.0,
                "challenger_max_dd": 0.0,
            }

        diff = []
        for _ in range(self.n_bootstrap):
            idx = np.random.choice(len(champ_returns), len(champ_returns), replace=True)
            diff.append(float(chall_returns[idx].mean() - champ_returns[idx].mean()))

        ci_low, ci_high = np.percentile(diff, [2.5, 97.5])
        challenger_sharpe = self._sharpe(chall_returns)
        challenger_max_dd = self._max_drawdown(chall_returns)
        promote = bool(ci_low > 0 and challenger_sharpe >= 0.5 and challenger_max_dd > -0.20)
        return promote, {
            "ci_low": float(ci_low),
            "ci_high": float(ci_high),
            "challenger_sharpe": float(challenger_sharpe),
            "challenger_max_dd": float(challenger_max_dd),
        }

    def _simulate(self, model) -> np.ndarray:
        if hasattr(model, "simulate_returns"):
            return np.asarray(model.simulate_returns(self.holdout), dtype=float)
        if "returns" in self.holdout.columns:
            return self.holdout["returns"].to_numpy(dtype=float)
        return np.array([], dtype=float)

    @staticmethod
    def _sharpe(returns: np.ndarray) -> float:
        std = returns.std(ddof=0)
        return 0.0 if std == 0 else float(returns.mean() / std * np.sqrt(252))

    @staticmethod
    def _max_drawdown(returns: np.ndarray) -> float:
        equity = np.cumprod(1 + returns)
        peak = np.maximum.accumulate(equity)
        dd = equity / peak - 1.0
        return float(dd.min())
