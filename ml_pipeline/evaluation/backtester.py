from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestStats:
    """Core strategy statistics."""

    total_return: float
    sharpe: float
    max_drawdown: float
    win_rate: float


class VectorizedBacktester:
    """Simple vectorized return simulator for regression tests and model gates."""

    def run(
        self, returns: pd.Series, positions: pd.Series, fee_rate: float = 0.0005
    ) -> BacktestStats:
        """Backtest aligned returns and target positions with transaction costs."""

        aligned = pd.concat([returns, positions], axis=1).dropna()
        aligned.columns = ["returns", "positions"]
        turnover = aligned["positions"].diff().abs().fillna(aligned["positions"].abs())
        strategy_returns = aligned["positions"].shift().fillna(0.0) * aligned["returns"]
        strategy_returns = strategy_returns - turnover * fee_rate
        equity = (1 + strategy_returns).cumprod()
        drawdown = equity / equity.cummax() - 1.0
        wins = strategy_returns[strategy_returns != 0] > 0
        std = strategy_returns.std(ddof=0)
        sharpe = 0.0 if std == 0 else float(strategy_returns.mean() / std * np.sqrt(252))
        return BacktestStats(
            total_return=float(equity.iloc[-1] - 1.0) if len(equity) else 0.0,
            sharpe=sharpe,
            max_drawdown=float(drawdown.min()) if len(drawdown) else 0.0,
            win_rate=float(wins.mean()) if len(wins) else 0.0,
        )
