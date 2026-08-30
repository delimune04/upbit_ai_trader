from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.models.base_model import BaseModel, Prediction


@dataclass(frozen=True)
class RoutedPrediction:
    """Prediction plus routing metadata for audit logs."""

    prediction: Prediction
    weights: dict[str, float]


class EnsembleRouter:
    """Confidence-weighted router for multiple healthy inference models."""

    def __init__(self, models: list[BaseModel]) -> None:
        self.models = models

    def predict(self, features: np.ndarray) -> RoutedPrediction:
        """Average healthy model predictions weighted by confidence."""

        predictions = [model.predict(features) for model in self.models if model.is_healthy]
        if not predictions:
            raise RuntimeError("no healthy models available")

        weights_raw = np.array([max(pred.confidence, 1e-6) for pred in predictions], dtype=float)
        weights = weights_raw / weights_raw.sum()
        direction = float(np.dot(weights, [pred.direction for pred in predictions]))
        expected_return = float(np.dot(weights, [pred.expected_return for pred in predictions]))
        expected_vol = float(np.dot(weights, [pred.expected_vol for pred in predictions]))
        confidence = float(np.dot(weights, [pred.confidence for pred in predictions]))
        version = "+".join(pred.model_version for pred in predictions)

        return RoutedPrediction(
            prediction=Prediction(
                direction=float(np.clip(direction, -1.0, 1.0)),
                confidence=float(np.clip(confidence, 0.0, 1.0)),
                expected_return=expected_return,
                expected_vol=max(expected_vol, 0.0),
                horizon_minutes=predictions[0].horizon_minutes,
                model_version=version,
            ),
            weights={
                pred.model_version: float(weight)
                for pred, weight in zip(predictions, weights, strict=True)
            },
        )
