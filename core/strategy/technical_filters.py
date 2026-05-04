from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RuleSignal:
    """Rule-engine output where positive scores favor entry and negative scores favor exit."""

    score: float
    reasons: list[str] = field(default_factory=list)
    components: dict[str, float] = field(default_factory=dict)


class TechnicalRuleEngine:
    """EMA/RSI/MACD/BB/OBV/ADX baseline filters for Phase 0 trading."""

    def __init__(
        self,
        ema_fast: int = 12,
        ema_slow: int = 26,
        rsi_period: int = 14,
        adx_period: int = 14,
    ) -> None:
        self.ema_fast = ema_fast
        self.ema_slow = ema_slow
        self.rsi_period = rsi_period
        self.adx_period = adx_period

    def evaluate(self, ohlcv_df: pd.DataFrame | None) -> RuleSignal:
        """Evaluate the latest OHLCV window and return a bounded directional score."""

        if ohlcv_df is None or ohlcv_df.empty or len(ohlcv_df) < max(self.ema_slow, 30):
            return RuleSignal(0.0, ["insufficient_data"], {})
        required = {"open", "high", "low", "close", "volume"}
        if not required.issubset(ohlcv_df.columns):
            return RuleSignal(0.0, ["missing_ohlcv_columns"], {})

        df = ohlcv_df.copy()
        if not np.isfinite(df[list(required)].to_numpy(dtype=float)).all():
            return RuleSignal(0.0, ["bad_ohlcv"], {})

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        ema_fast = close.ewm(span=self.ema_fast, adjust=False).mean()
        ema_slow = close.ewm(span=self.ema_slow, adjust=False).mean()
        ema_score = np.tanh(((ema_fast.iloc[-1] / ema_slow.iloc[-1]) - 1.0) * 40.0)

        rsi = self._rsi(close, self.rsi_period)
        latest_rsi = rsi.iloc[-1]
        rsi_score = 0.0
        if latest_rsi < 30:
            rsi_score = 0.45
        elif latest_rsi > 70:
            rsi_score = -0.45

        macd = ema_fast - ema_slow
        macd_signal = macd.ewm(span=9, adjust=False).mean()
        macd_score = float(np.tanh((macd.iloc[-1] - macd_signal.iloc[-1]) / close.iloc[-1] * 120.0))

        bb_mid = close.rolling(20).mean()
        bb_std = close.rolling(20).std(ddof=0)
        bb_z = (close.iloc[-1] - bb_mid.iloc[-1]) / max(bb_std.iloc[-1], 1e-8)
        bb_score = float(np.clip(-bb_z / 3.0, -0.35, 0.35))

        obv = (np.sign(close.diff().fillna(0.0)) * volume).cumsum()
        obv_slope = obv.diff(5).iloc[-1] / max(volume.rolling(20).mean().iloc[-1], 1e-8)
        obv_score = float(np.tanh(obv_slope / 8.0))

        adx = self._adx(df, self.adx_period)
        trend_weight = 1.0 if adx.iloc[-1] >= 20 else 0.65

        components = {
            "ema": float(ema_score),
            "rsi": float(rsi_score),
            "macd": float(macd_score),
            "bb": float(bb_score),
            "obv": float(obv_score),
            "adx": float(adx.iloc[-1]),
        }
        score = (
            0.30 * components["ema"]
            + 0.20 * components["rsi"]
            + 0.20 * components["macd"]
            + 0.15 * components["bb"]
            + 0.15 * components["obv"]
        ) * trend_weight
        score = float(np.clip(score, -1.0, 1.0))

        reasons = [name for name, value in components.items() if name != "adx" and abs(value) > 0.1]
        if not reasons:
            reasons = ["neutral"]
        return RuleSignal(score=score, reasons=reasons, components=components)

    @staticmethod
    def _rsi(close: pd.Series, period: int) -> pd.Series:
        delta = close.diff()
        gains = delta.clip(lower=0.0)
        losses = -delta.clip(upper=0.0)
        avg_gain = gains.ewm(alpha=1 / period, adjust=False).mean()
        avg_loss = losses.ewm(alpha=1 / period, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        return (100 - (100 / (1 + rs))).fillna(50.0)

    @staticmethod
    def _adx(df: pd.DataFrame, period: int) -> pd.Series:
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)

        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

        tr = pd.concat(
            [
                high - low,
                (high - close.shift()).abs(),
                (low - close.shift()).abs(),
            ],
            axis=1,
        ).max(axis=1)

        atr = tr.ewm(alpha=1 / period, adjust=False).mean().replace(0, np.nan)
        plus_di = 100 * plus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr
        minus_di = 100 * minus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr
        dx = ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)) * 100
        return dx.ewm(alpha=1 / period, adjust=False).mean().fillna(0.0)
