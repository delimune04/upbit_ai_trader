from __future__ import annotations

import json
import sqlite3
from collections import deque
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from core.models.base_model import BaseModel, Prediction, prediction_to_dict
from core.strategy.risk_manager import RiskManager
from core.strategy.technical_filters import RuleSignal, TechnicalRuleEngine


class Action(Enum):
    """Trade actions supported by the spot Upbit execution layer."""

    LONG = 1
    SHORT = -1
    HOLD = 0
    EXIT = 2


@dataclass(frozen=True)
class TradeSignal:
    """Decision result passed from strategy to execution."""

    action: Action
    size_pct: float
    reason: str
    components: dict[str, float | str | bool | dict[str, float]]


class PortfolioView(Protocol):
    """Minimal portfolio interface needed by the decision engine."""

    def has_position(self) -> bool:
        """Return whether the account currently holds the traded asset."""

    @property
    def equity_krw(self):
        """Return total equity as a Decimal-like value."""

    @property
    def cash_krw(self):
        """Return available cash as a Decimal-like value."""


class DecisionAuditSink(Protocol):
    """Dedicated audit sink for persisting decision reasoning."""

    def write(self, signal: TradeSignal, components: dict[str, object]) -> None:
        """Persist a decision and its inputs."""


class SqliteDecisionAuditSink:
    """SQLite WAL audit log for every decision made by the strategy engine."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    action TEXT NOT NULL,
                    size_pct REAL NOT NULL,
                    reason TEXT NOT NULL,
                    components_json TEXT NOT NULL
                )
                """)

    def write(self, signal: TradeSignal, components: dict[str, object]) -> None:
        """Insert one immutable decision record for later audit and dashboards."""

        payload = {
            "signal": {
                **asdict(signal),
                "action": signal.action.name,
            },
            "components": components,
        }
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO decisions (created_at, action, size_pct, reason, components_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(UTC).isoformat(),
                    signal.action.name,
                    signal.size_pct,
                    signal.reason,
                    json.dumps(payload, default=str, sort_keys=True),
                ),
            )


class HybridDecisionEngine:
    """Hybrid ML+rule engine with conservative entry and aggressive exit semantics."""

    def __init__(
        self,
        ml_model: BaseModel,
        rule_engine: TechnicalRuleEngine,
        risk_manager: RiskManager,
        confidence_threshold: float = 0.65,
        abstention_recent_window: int = 20,
        audit_sink: DecisionAuditSink | None = None,
    ) -> None:
        self.ml = ml_model
        self.rules = rule_engine
        self.risk = risk_manager
        self.conf_th = confidence_threshold
        self.audit_sink = audit_sink
        self._recent_outcomes: deque[int] = deque(maxlen=abstention_recent_window)

    def decide(
        self, features: np.ndarray, ohlcv_df: pd.DataFrame | None, portfolio: PortfolioView | None
    ) -> TradeSignal:
        """Return a trade signal and persist decision reasoning when an audit sink exists."""

        signal_components: dict[str, object] = {}
        if portfolio is None:
            return self._audit(TradeSignal(Action.HOLD, 0.0, "missing_portfolio", {}), {})
        if not np.isfinite(features).all():
            return self._audit(TradeSignal(Action.HOLD, 0.0, "bad_features", {}), {})
        if self.risk.is_in_kill_switch(getattr(portfolio, "equity_krw", None)):
            return self._audit(TradeSignal(Action.HOLD, 0.0, "kill_switch_active", {}), {})
        if not self.ml.is_healthy:
            return self._fallback_to_rules(ohlcv_df, portfolio, reason="ml_unhealthy")

        try:
            pred = self.ml.predict(features)
        except Exception as exc:
            return self._fallback_to_rules(ohlcv_df, portfolio, reason=f"ml_error:{exc}")

        signal_components["prediction"] = prediction_to_dict(pred)
        confidence = pred.confidence if np.isfinite(pred.confidence) else 0.0
        dyn_threshold = self._dynamic_threshold()
        if confidence < dyn_threshold:
            return self._audit(
                TradeSignal(
                    Action.HOLD,
                    0.0,
                    f"low_confidence({confidence:.2f}<{dyn_threshold:.2f})",
                    {"ml_conf": float(confidence), "threshold": float(dyn_threshold)},
                ),
                signal_components,
            )

        rule_signal = self.rules.evaluate(ohlcv_df)
        signal_components["rule_signal"] = {
            "score": rule_signal.score,
            "reasons": rule_signal.reasons,
            "components": rule_signal.components,
        }

        ml_bullish = pred.direction > 0.2
        ml_bearish = pred.direction < -0.2
        rule_bullish = rule_signal.score > 0.3
        rule_bearish = rule_signal.score < -0.3
        held = portfolio.has_position()

        if not held and ml_bullish and rule_bullish:
            size = self._size_position(pred, rule_signal, portfolio)
            return self._audit(
                TradeSignal(
                    Action.LONG,
                    size,
                    "ml+rule agree LONG",
                    {
                        "ml_dir": float(pred.direction),
                        "ml_conf": float(confidence),
                        "rule_score": float(rule_signal.score),
                    },
                ),
                signal_components,
            )

        if held and (ml_bearish or rule_bearish):
            return self._audit(
                TradeSignal(
                    Action.EXIT,
                    1.0,
                    f"exit triggered (ml={ml_bearish}, rule={rule_bearish})",
                    {"ml_dir": float(pred.direction), "rule_score": float(rule_signal.score)},
                ),
                signal_components,
            )

        return self._audit(
            TradeSignal(
                Action.HOLD,
                0.0,
                "no agreement",
                {"ml_dir": float(pred.direction), "rule_score": float(rule_signal.score)},
            ),
            signal_components,
        )

    def record_outcome(self, won: bool) -> None:
        """Record a realized outcome to tune the abstention threshold."""

        self._recent_outcomes.append(1 if won else 0)

    def _size_position(
        self, pred: Prediction, rule_signal: RuleSignal, portfolio: PortfolioView
    ) -> float:
        kelly = pred.expected_return / max(pred.expected_vol**2, 1e-4)
        size = kelly * pred.confidence * abs(rule_signal.score)
        capped = self.risk.cap_position_size(
            size,
            cash_krw=getattr(portfolio, "cash_krw", None),
            equity_krw=getattr(portfolio, "equity_krw", None),
        )
        return float(np.clip(capped, 0.0, float(self.risk.config.max_position_pct)))

    def _dynamic_threshold(self) -> float:
        if len(self._recent_outcomes) < 10:
            return self.conf_th
        win_rate = float(np.mean(self._recent_outcomes))
        adj = max(0.0, 0.5 - win_rate) * 0.4
        return min(self.conf_th + adj, 0.85)

    def _fallback_to_rules(
        self, ohlcv_df: pd.DataFrame | None, portfolio: PortfolioView, reason: str
    ) -> TradeSignal:
        rule_signal = self.rules.evaluate(ohlcv_df)
        components = {"rule_score": float(rule_signal.score), "fallback_reason": reason}
        if rule_signal.score > 0.6 and not portfolio.has_position():
            return self._audit(TradeSignal(Action.LONG, 0.05, f"fallback:{reason}", components), {})
        if rule_signal.score < -0.6 and portfolio.has_position():
            return self._audit(TradeSignal(Action.EXIT, 1.0, f"fallback:{reason}", components), {})
        return self._audit(TradeSignal(Action.HOLD, 0.0, f"fallback:{reason}", components), {})

    def _audit(self, signal: TradeSignal, components: dict[str, object]) -> TradeSignal:
        if self.audit_sink is not None:
            self.audit_sink.write(signal, components)
        return signal
