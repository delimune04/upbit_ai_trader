from __future__ import annotations

import numpy as np
import pandas as pd

from core.assets.types import AssetSignal, Instrument
from core.strategy.technical_filters import TechnicalRuleEngine


class SlowSignalEngine:
    """Daily-to-hourly technical signal engine favoring stability over speed."""

    def __init__(self) -> None:
        self.rules = TechnicalRuleEngine(ema_fast=20, ema_slow=60, rsi_period=14)

    def from_ohlcv(self, instrument: Instrument, ohlcv_df: pd.DataFrame | None) -> AssetSignal:
        """Convert OHLCV history into a conservative signal for allocation."""

        if ohlcv_df is None or ohlcv_df.empty:
            return AssetSignal(instrument, 0.0, 0.0, 0.0, 1.0, "no_history")
        rule = self.rules.evaluate(ohlcv_df)
        returns = ohlcv_df["close"].astype(float).pct_change().dropna()
        vol = float(returns.rolling(20).std().iloc[-1]) if len(returns) >= 20 else 1.0
        momentum = float(
            ohlcv_df["close"].iloc[-1] / ohlcv_df["close"].iloc[max(0, len(ohlcv_df) - 20)] - 1.0
        )
        score = float(np.clip(0.65 * rule.score + 0.35 * np.tanh(momentum * 8.0), -1.0, 1.0))
        confidence = float(np.clip(0.55 + abs(score) * 0.35, 0.0, 0.9))
        return AssetSignal(
            instrument=instrument,
            score=score,
            confidence=confidence,
            expected_return=momentum,
            expected_vol=max(vol, 1e-4),
            reason="slow_technical",
        )
