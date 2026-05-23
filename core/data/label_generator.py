from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TripleBarrierConfig:
    """Triple-barrier labeling parameters expressed as fractional returns."""

    horizon: int
    profit_take: float
    stop_loss: float


def generate_triple_barrier_labels(close: pd.Series, config: TripleBarrierConfig) -> pd.DataFrame:
    """Label each bar by which barrier its forward path hits first.

    Returns a frame aligned to ``close.index`` with columns:
    ``label`` (1 profit-take, -1 stop-loss, 0 timeout/no-hit),
    ``horizon`` (bars until resolution), and ``ret`` (realized return at resolution).
    """

    if config.horizon < 1:
        raise ValueError("horizon must be >= 1")

    values = close.astype(float).to_numpy()
    n = len(values)
    labels: list[int] = []
    horizons: list[int] = []
    rets: list[float] = []

    for i in range(n):
        entry = values[i]
        max_j = min(config.horizon, n - 1 - i)
        label = 0
        resolved_at = max_j
        realized = (values[i + max_j] - entry) / entry if max_j > 0 and entry != 0 else 0.0

        for j in range(1, max_j + 1):
            ret = (values[i + j] - entry) / entry if entry != 0 else 0.0
            if ret >= config.profit_take:
                label, resolved_at, realized = 1, j, ret
                break
            if ret <= -config.stop_loss:
                label, resolved_at, realized = -1, j, ret
                break

        labels.append(label)
        horizons.append(resolved_at)
        rets.append(realized)

    return pd.DataFrame({"label": labels, "horizon": horizons, "ret": rets}, index=close.index)
