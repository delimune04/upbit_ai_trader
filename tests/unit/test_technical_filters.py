from __future__ import annotations

import numpy as np
import pandas as pd

from core.strategy.technical_filters import TechnicalRuleEngine


def ohlcv(close: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": np.full_like(close, 10.0),
        }
    )


def test_insufficient_data_returns_neutral() -> None:
    signal = TechnicalRuleEngine().evaluate(ohlcv(np.array([1.0, 2.0])))

    assert signal.score == 0.0
    assert "insufficient_data" in signal.reasons


def test_evaluate_returns_bounded_score() -> None:
    close = np.linspace(100, 120, 80)
    signal = TechnicalRuleEngine().evaluate(ohlcv(close))

    assert -1.0 <= signal.score <= 1.0
    assert signal.components
