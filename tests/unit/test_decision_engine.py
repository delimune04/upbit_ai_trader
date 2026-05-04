from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

import numpy as np

from core.config import RiskConfig
from core.models.base_model import BaseModel, Prediction
from core.strategy.decision_engine import Action, HybridDecisionEngine
from core.strategy.risk_manager import RiskManager
from core.strategy.technical_filters import RuleSignal


class FakeModel(BaseModel):
    def __init__(self, prediction: Prediction, healthy: bool = True) -> None:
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


class FakeRules:
    def __init__(self, score: float) -> None:
        self.signal = RuleSignal(score=score, reasons=["fake"], components={"fake": score})

    def evaluate(self, ohlcv_df):
        return self.signal


@dataclass
class FakePortfolio:
    held: bool = False
    equity_krw: Decimal = Decimal("1000000")
    cash_krw: Decimal = Decimal("1000000")

    def has_position(self) -> bool:
        return self.held


def prediction(
    direction: float = 0.6,
    confidence: float = 0.9,
    expected_return: float = 0.003,
    expected_vol: float = 0.05,
) -> Prediction:
    return Prediction(
        direction=direction,
        confidence=confidence,
        expected_return=expected_return,
        expected_vol=expected_vol,
        horizon_minutes=15,
        model_version="test",
    )


def engine(model: BaseModel, rule_score: float) -> HybridDecisionEngine:
    return HybridDecisionEngine(
        model,
        FakeRules(rule_score),  # type: ignore[arg-type]
        RiskManager(RiskConfig()),
        confidence_threshold=0.65,
    )


def test_ml_and_rule_bullish_enters_long() -> None:
    signal = engine(FakeModel(prediction()), 0.7).decide(
        np.zeros((120, 32)), None, FakePortfolio(held=False)
    )

    assert signal.action is Action.LONG
    assert 0 < signal.size_pct <= 0.30


def test_ml_bullish_rule_bearish_holds() -> None:
    signal = engine(FakeModel(prediction(direction=0.8)), -0.7).decide(
        np.zeros((120, 32)), None, FakePortfolio(held=False)
    )

    assert signal.action is Action.HOLD
    assert signal.reason == "no agreement"


def test_holding_and_ml_bearish_exits_even_when_rules_neutral() -> None:
    signal = engine(FakeModel(prediction(direction=-0.8)), 0.0).decide(
        np.zeros((120, 32)), None, FakePortfolio(held=True)
    )

    assert signal.action is Action.EXIT


def test_ml_unhealthy_falls_back_to_rules() -> None:
    signal = engine(FakeModel(prediction(), healthy=False), 0.8).decide(
        np.zeros((120, 32)), None, FakePortfolio(held=False)
    )

    assert signal.action is Action.LONG
    assert signal.reason.startswith("fallback:ml_unhealthy")
    assert signal.size_pct == 0.05


def test_low_confidence_holds() -> None:
    signal = engine(FakeModel(prediction(confidence=0.3)), 0.8).decide(
        np.zeros((120, 32)), None, FakePortfolio(held=False)
    )

    assert signal.action is Action.HOLD
    assert signal.reason.startswith("low_confidence")


def test_bad_features_hold_without_predicting() -> None:
    features = np.zeros((120, 32))
    features[0, 0] = np.nan
    signal = engine(FakeModel(prediction()), 0.8).decide(features, None, FakePortfolio())

    assert signal.action is Action.HOLD
    assert signal.reason == "bad_features"


def test_all_recent_losses_raise_dynamic_threshold_to_cap() -> None:
    decision_engine = engine(FakeModel(prediction()), 0.8)
    for _ in range(20):
        decision_engine.record_outcome(False)

    assert decision_engine._dynamic_threshold() == 0.85
