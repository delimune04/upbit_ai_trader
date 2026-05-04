from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Prediction:
    """Standard inference output shared by all prediction models."""

    direction: float
    confidence: float
    expected_return: float
    expected_vol: float
    horizon_minutes: int
    model_version: str
    raw_logits: np.ndarray | None = None


class BaseModel(ABC):
    """Inference-only model interface used by the live trading loop."""

    version: str

    @abstractmethod
    def predict(self, features: np.ndarray) -> Prediction:
        """Run one prediction for a feature window."""

    @abstractmethod
    def warmup(self) -> None:
        """Load and warm the model so the first live tick avoids cold-start latency."""

    @property
    @abstractmethod
    def is_healthy(self) -> bool:
        """Return whether recent predictions were finite and operational."""


class StaticPredictionModel(BaseModel):
    """Small deterministic model useful for dry-runs and tests."""

    def __init__(self, prediction: Prediction, healthy: bool = True) -> None:
        self._prediction = prediction
        self.version = prediction.model_version
        self._healthy = healthy

    def predict(self, features: np.ndarray) -> Prediction:
        if not np.isfinite(features).all():
            self._healthy = False
            raise ValueError("features contain NaN or Inf")
        return self._prediction

    def warmup(self) -> None:
        return None

    @property
    def is_healthy(self) -> bool:
        return self._healthy


def prediction_to_dict(prediction: Prediction) -> dict[str, Any]:
    """Convert a prediction to JSON-friendly primitives for logs and audits."""

    return {
        "direction": float(prediction.direction),
        "confidence": float(prediction.confidence),
        "expected_return": float(prediction.expected_return),
        "expected_vol": float(prediction.expected_vol),
        "horizon_minutes": int(prediction.horizon_minutes),
        "model_version": prediction.model_version,
    }
