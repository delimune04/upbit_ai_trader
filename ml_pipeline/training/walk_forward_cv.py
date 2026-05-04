from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Fold:
    """Train/validation indices for one purged walk-forward fold."""

    train_idx: np.ndarray
    val_idx: np.ndarray


class PurgedWalkForwardSplit:
    """Time-ordered splits with horizon purge and embargo to reduce leakage."""

    def __init__(self, n_splits: int = 5, horizon: int = 15, embargo: int = 1440) -> None:
        self.n_splits = n_splits
        self.horizon = horizon
        self.embargo = embargo

    def split(self, n_samples: int) -> list[Fold]:
        """Return walk-forward folds over integer sample positions."""

        if n_samples <= self.n_splits + self.horizon + self.embargo:
            raise ValueError("not enough samples for purged walk-forward split")
        fold_size = n_samples // (self.n_splits + 1)
        folds: list[Fold] = []
        for fold in range(self.n_splits):
            val_start = fold_size * (fold + 1)
            val_end = min(val_start + fold_size, n_samples)
            train_end = max(0, val_start - self.horizon - self.embargo)
            train_idx = np.arange(0, train_end)
            val_idx = np.arange(val_start, val_end)
            if len(train_idx) and len(val_idx):
                folds.append(Fold(train_idx=train_idx, val_idx=val_idx))
        return folds
