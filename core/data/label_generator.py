from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TripleBarrierConfig:
    """Configuration for Lopez de Prado style triple-barrier labels."""

    horizon: int = 15
    profit_take: float = 0.004
    stop_loss: float = 0.003


def generate_triple_barrier_labels(
    close: pd.Series, config: TripleBarrierConfig | None = None
) -> pd.DataFrame:
    """Generate labels with profit, stop and vertical time barriers."""

    cfg = config or TripleBarrierConfig()
    prices = close.astype(float).reset_index(drop=True)
    rows: list[dict[str, float | int]] = []

    for idx in range(len(prices)):
        if idx + cfg.horizon >= len(prices):
            rows.append({"label": 0, "return": np.nan, "horizon": 0})
            continue
        entry = prices.iloc[idx]
        window = prices.iloc[idx + 1 : idx + cfg.horizon + 1]
        rel = window / entry - 1.0
        hit_pt = rel[rel >= cfg.profit_take]
        hit_sl = rel[rel <= -cfg.stop_loss]

        first_pt = hit_pt.index[0] if not hit_pt.empty else None
        first_sl = hit_sl.index[0] if not hit_sl.empty else None
        if first_pt is not None and (first_sl is None or first_pt < first_sl):
            label, exit_idx = 1, first_pt
        elif first_sl is not None:
            label, exit_idx = -1, first_sl
        else:
            final_return = rel.iloc[-1]
            label = 1 if final_return > 0 else -1 if final_return < 0 else 0
            exit_idx = window.index[-1]

        rows.append(
            {
                "label": label,
                "return": float(prices.iloc[exit_idx] / entry - 1.0),
                "horizon": int(exit_idx - idx),
            }
        )

    return pd.DataFrame(rows, index=close.index)
