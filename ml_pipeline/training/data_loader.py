from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover
    torch = None
    Dataset = object


@dataclass(frozen=True)
class DatasetConfig:
    """Feature window settings for supervised return prediction."""

    sequence_length: int = 120
    horizon: int = 15
    feature_columns: tuple[str, ...] = ()
    target_column: str = "future_return"


class TimeSeriesDataset(Dataset):
    """Torch dataset that yields purged time-window features and future returns."""

    def __init__(self, frame: pd.DataFrame, config: DatasetConfig) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for TimeSeriesDataset")
        self.frame = frame.reset_index(drop=True)
        self.config = config
        self.features = self.frame[list(config.feature_columns)].to_numpy(dtype=np.float32)
        self.targets = self.frame[config.target_column].to_numpy(dtype=np.float32)
        self.valid_starts = np.arange(0, len(self.frame) - config.sequence_length - config.horizon)

    def __len__(self) -> int:
        return len(self.valid_starts)

    def __getitem__(self, idx: int):
        start = self.valid_starts[idx]
        end = start + self.config.sequence_length
        target_idx = end + self.config.horizon - 1
        x = torch.from_numpy(self.features[start:end])
        y = torch.tensor(self.targets[target_idx], dtype=torch.float32)
        return x, y


def add_future_return(frame: pd.DataFrame, horizon: int, close_col: str = "close") -> pd.DataFrame:
    """Add a future return target column without shuffling time."""

    out = frame.copy()
    out["future_return"] = out[close_col].shift(-horizon) / out[close_col] - 1.0
    return out.dropna(subset=["future_return"])
