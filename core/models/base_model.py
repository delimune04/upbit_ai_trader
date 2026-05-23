from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Prediction:
    """Directional return forecast with calibrated uncertainty."""

    direction: float
    confidence: float
    expected_return: float
    expected_vol: float
    horizon_minutes: int
    model_version: str


def prediction_to_dict(prediction: Prediction) -> dict[str, float | int | str]:
    """Serialize a Prediction for audit logging and dashboards."""

    return asdict(prediction)


class BaseModel(ABC):
    """Inference contract every predictor must satisfy for the decision engine."""

    version: str = "base"

    @abstractmethod
    def predict(self, features: np.ndarray) -> Prediction:
        """Return a Prediction for one feature window."""

    @abstractmethod
    def warmup(self) -> None:
        """Eagerly initialize weights/JIT so the first live call is fast."""

    @property
    @abstractmethod
    def is_healthy(self) -> bool:
        """Return whether the model is safe to trade on right now."""


class StaticPredictionModel(BaseModel):
    """Deterministic model used as a rules-only placeholder when no ML is loaded."""

    def __init__(self, prediction: Prediction, healthy: bool = False) -> None:
        self.prediction = prediction
        self.version = prediction.model_version
        self._healthy = healthy

    def predict(self, features: np.ndarray) -> Prediction:
        return self.prediction

    def warmup(self) -> None:
        return None

    @property
    def is_healthy(self) -> bool:
        return self._healthy
