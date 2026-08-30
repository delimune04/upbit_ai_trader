from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from decimal import Decimal

import numpy as np
import pandas as pd

try:
    import redis.asyncio as redis_async
except ImportError:  # pragma: no cover
    redis_async = None


@dataclass(frozen=True)
class Tick:
    """Normalized Upbit tick used by the feature store."""

    market: str
    trade_price: Decimal
    trade_volume: Decimal
    timestamp: datetime


class FeatureStore:
    """Redis-backed rolling feature cache with an in-memory fallback window."""

    def __init__(
        self,
        redis_url: str | None = None,
        sequence_length: int = 120,
        feature_count: int = 32,
        namespace: str = "trader:features",
    ) -> None:
        self.sequence_length = sequence_length
        self.feature_count = feature_count
        self.namespace = namespace
        self._ticks: deque[Tick] = deque(maxlen=sequence_length * 120)
        self._redis = (
            redis_async.from_url(redis_url, decode_responses=True)
            if redis_url and redis_async
            else None
        )

    async def update_tick(self, tick: Tick) -> None:
        """Append a tick and write the latest value to Redis when configured."""

        self._ticks.append(tick)
        if self._redis is not None:
            payload = asdict(tick)
            payload["trade_price"] = str(tick.trade_price)
            payload["trade_volume"] = str(tick.trade_volume)
            payload["timestamp"] = tick.timestamp.isoformat()
            await self._redis.set(f"{self.namespace}:latest_tick", json.dumps(payload), ex=600)

    def ohlcv_df(self) -> pd.DataFrame:
        """Return one-minute OHLCV bars built from the rolling tick window."""

        if not self._ticks:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        rows = [
            {
                "timestamp": tick.timestamp.astimezone(UTC),
                "price": float(tick.trade_price),
                "volume": float(tick.trade_volume),
            }
            for tick in self._ticks
        ]
        df = pd.DataFrame(rows).set_index("timestamp").sort_index()
        ohlc = df["price"].resample("1min").ohlc()
        volume = df["volume"].resample("1min").sum()
        out = ohlc.join(volume.rename("volume")).dropna()
        return out.tail(self.sequence_length)

    def window_array(self) -> np.ndarray:
        """Return a fixed `(sequence_length, feature_count)` float32 feature matrix."""

        ohlcv = self.ohlcv_df()
        if len(ohlcv) < self.sequence_length:
            pad = np.zeros((self.sequence_length, self.feature_count), dtype=np.float32)
            if ohlcv.empty:
                return pad
            features = self._build_features(ohlcv)
            pad[-len(features) :] = features
            return pad
        return self._build_features(ohlcv.tail(self.sequence_length))

    def _build_features(self, ohlcv: pd.DataFrame) -> np.ndarray:
        close = ohlcv["close"].astype(float)
        volume = ohlcv["volume"].astype(float)
        returns = close.pct_change().fillna(0.0)
        ema_fast = close.ewm(span=12, adjust=False).mean()
        ema_slow = close.ewm(span=26, adjust=False).mean()
        rsi = self._rsi(close, 14)
        macd = ema_fast - ema_slow
        bb_mid = close.rolling(20, min_periods=1).mean()
        bb_std = close.rolling(20, min_periods=1).std(ddof=0).fillna(0.0)
        bb_width = (bb_std * 4) / close.replace(0, np.nan)
        vol_z = (volume - volume.rolling(20, min_periods=1).mean()) / (
            volume.rolling(20, min_periods=1).std(ddof=0).replace(0, np.nan)
        )

        frame = pd.DataFrame(
            {
                "open": ohlcv["open"],
                "high": ohlcv["high"],
                "low": ohlcv["low"],
                "close": close,
                "volume": volume,
                "return_1": returns,
                "return_5": close.pct_change(5).fillna(0.0),
                "ema_fast_ratio": (ema_fast / close - 1.0).fillna(0.0),
                "ema_slow_ratio": (ema_slow / close - 1.0).fillna(0.0),
                "rsi": (rsi / 100.0).fillna(0.5),
                "macd_ratio": (macd / close).fillna(0.0),
                "bb_width": bb_width.fillna(0.0),
                "bb_pos": ((close - bb_mid) / bb_std.replace(0, np.nan)).fillna(0.0),
                "volume_z": vol_z.fillna(0.0),
            }
        )
        values = frame.to_numpy(dtype=np.float32)
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        if values.shape[1] < self.feature_count:
            values = np.pad(values, ((0, 0), (0, self.feature_count - values.shape[1])))
        return values[:, : self.feature_count].astype(np.float32)

    @staticmethod
    def _rsi(close: pd.Series, period: int) -> pd.Series:
        delta = close.diff()
        gain = delta.clip(lower=0.0)
        loss = -delta.clip(upper=0.0)
        avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        return (100 - 100 / (1 + rs)).fillna(50.0)


def tick_from_upbit_payload(payload: dict[str, object]) -> Tick:
    """Convert a public Upbit WebSocket tick payload into a normalized tick."""

    ts_ms = int(payload.get("trade_timestamp") or payload.get("timestamp") or 0)
    timestamp = datetime.fromtimestamp(ts_ms / 1000, UTC) if ts_ms else datetime.now(UTC)
    return Tick(
        market=str(payload["code"]),
        trade_price=Decimal(str(payload["trade_price"])),
        trade_volume=Decimal(str(payload.get("trade_volume", "0"))),
        timestamp=timestamp,
    )
