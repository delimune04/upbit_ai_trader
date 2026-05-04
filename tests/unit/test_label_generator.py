from __future__ import annotations

import pandas as pd

from core.data.label_generator import TripleBarrierConfig, generate_triple_barrier_labels


def test_profit_take_barrier_labels_positive() -> None:
    close = pd.Series([100, 101, 102, 103, 104])
    labels = generate_triple_barrier_labels(
        close, TripleBarrierConfig(horizon=3, profit_take=0.01, stop_loss=0.01)
    )

    assert labels.iloc[0]["label"] == 1
    assert labels.iloc[0]["horizon"] == 1


def test_stop_loss_barrier_labels_negative() -> None:
    close = pd.Series([100, 99, 98, 97, 96])
    labels = generate_triple_barrier_labels(
        close, TripleBarrierConfig(horizon=3, profit_take=0.01, stop_loss=0.01)
    )

    assert labels.iloc[0]["label"] == -1
    assert labels.iloc[0]["horizon"] == 1
