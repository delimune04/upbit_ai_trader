from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd

_OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")


@dataclass(frozen=True)
class Tick:
    """Normalized public trade tick from the Upbit WebSocket feed."""

    market: str
    trade_price: Decimal
    trade_volume: Decimal
    timestamp: datetime
    ask_bid: str = ""


def _to_decimal(value: object, default: str = "0") -> Decimal:
    try:
        return Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return Decimal(default)


def tick_from_upbit_payload(payload: dict[str, object]) -> Tick:
    """Build a Tick from an Upbit WebSocket trade payload."""

    raw_ts = payload.get("trade_timestamp") or payload.get("timestamp")
    if raw_ts is not None:
        timestamp = datetime.fromtimestamp(int(raw_ts) / 1000, tz=UTC)
    else:
        timestamp = datetime.now(UTC)
    return Tick(
        market=str(payload.get("code") or payload.get("market") or ""),
        trade_price=_to_decimal(payload.get("trade_price")),
        trade_volume=_to_decimal(payload.get("trade_volume")),
        timestamp=timestamp,
        ask_bid=str(payload.get("ask_bid", "")),
    )


class FeatureStore:
    """Aggregate ticks into OHLCV bars and produce a finite model feature window.

    State is kept in-process; ``redis_url`` is accepted for parity with the
    config wiring and reserved for future cross-process sharing.
    """

    def __init__(
        self,
        redis_url: str | None = None,
        sequence_length: int = 120,
        feature_count: int = 32,
        bar_interval_seconds: int = 60,
    ) -> None:
        self.redis_url = redis_url
        self.sequence_length = sequence_length
        self.feature_count = feature_count
        self.bar_interval_seconds = bar_interval_seconds
        # Keep enough history to warm up the longest rolling window plus the model window.
        self._max_bars = sequence_length + 60
        self._bars: deque[dict[str, float]] = deque(maxlen=self._max_bars)
        self._current: dict[str, float] | None = None
        self._current_bucket: datetime | None = None

    async def update_tick(self, tick: Tick) -> None:
        """Fold one tick into the forming bar, finalizing the previous bar on rollover."""

        bucket = self._bucket(tick.timestamp)
        price = float(tick.trade_price)
        volume = float(tick.trade_volume)
        if not (np.isfinite(price) and np.isfinite(volume)):
            return

        if self._current is None or self._current_bucket is None:
            self._current_bucket = bucket
            self._current = self._new_bar(price, volume)
            return

        if bucket > self._current_bucket:
            self._bars.append(self._current)
            self._current_bucket = bucket
            self._current = self._new_bar(price, volume)
            return

        bar = self._current
        bar["high"] = max(bar["high"], price)
        bar["low"] = min(bar["low"], price)
        bar["close"] = price
        bar["volume"] += volume

    def ohlcv_df(self) -> pd.DataFrame:
        """Return finalized plus in-progress bars as an OHLCV frame."""

        bars = list(self._bars)
        if self._current is not None:
            bars.append(self._current)
        if not bars:
            return pd.DataFrame(columns=list(_OHLCV_COLUMNS))
        return pd.DataFrame(bars, columns=list(_OHLCV_COLUMNS))

    def window_array(self) -> np.ndarray:
        """Return a finite ``(sequence_length, feature_count)`` model input window."""

        window = np.zeros((self.sequence_length, self.feature_count), dtype=np.float32)
        features = self._engineer(self.ohlcv_df())
        if features.size:
            rows = features[-self.sequence_length :]
            cols = min(features.shape[1], self.feature_count)
            window[-rows.shape[0] :, :cols] = rows[:, :cols]
        return np.nan_to_num(window, nan=0.0, posinf=0.0, neginf=0.0)

    def _bucket(self, ts: datetime) -> datetime:
        epoch = int(ts.timestamp())
        floored = epoch - (epoch % self.bar_interval_seconds)
        return datetime.fromtimestamp(floored, tz=UTC)

    @staticmethod
    def _new_bar(price: float, volume: float) -> dict[str, float]:
        return {"open": price, "high": price, "low": price, "close": price, "volume": volume}

    @staticmethod
    def _engineer(df: pd.DataFrame) -> np.ndarray:
        """Compute a z-normalized feature matrix from OHLCV bars."""

        if df.empty or len(df) < 2:
            return np.empty((0, 0), dtype=np.float32)

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        open_ = df["open"].astype(float)
        volume = df["volume"].astype(float)

        feats = pd.DataFrame(index=df.index)
        feats["log_return"] = np.log(close).diff()
        feats["hl_range"] = (high - low) / close.replace(0, np.nan)
        feats["oc_change"] = (close - open_) / open_.replace(0, np.nan)
        feats["log_volume"] = np.log1p(volume)
        feats["ema_fast_ratio"] = close.ewm(span=12, adjust=False).mean() / close - 1.0
        feats["ema_slow_ratio"] = close.ewm(span=26, adjust=False).mean() / close - 1.0
        feats["roll_mean_ratio"] = close.rolling(20, min_periods=1).mean() / close - 1.0
        feats["roll_vol"] = feats["log_return"].rolling(20, min_periods=1).std()
        feats["momentum_5"] = close.pct_change(5)
        feats["momentum_10"] = close.pct_change(10)

        matrix = feats.to_numpy(dtype=np.float64)
        matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
        mean = matrix.mean(axis=0, keepdims=True)
        std = matrix.std(axis=0, keepdims=True)
        normalized = (matrix - mean) / np.where(std > 1e-8, std, 1.0)
        return normalized.astype(np.float32)
