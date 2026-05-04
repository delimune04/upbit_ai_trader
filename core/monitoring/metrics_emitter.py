from __future__ import annotations

from decimal import Decimal

from prometheus_client import Counter, Gauge, Histogram, start_http_server

from core.strategy.decision_engine import TradeSignal

DECISIONS = Counter("trader_decisions_total", "Trade decisions", ["action", "reason"])
POSITION_PCT = Gauge("trader_position_pct", "Current position percentage")
EQUITY_KRW = Gauge("trader_equity_krw", "Current equity in KRW")
MODEL_LATENCY = Histogram("trader_model_latency_seconds", "Model inference latency")


class MetricsEmitter:
    """Prometheus metrics adapter for the trading loop."""

    def __init__(self, port: int | None = None) -> None:
        if port is not None:
            start_http_server(port)

    def emit_decision(
        self, signal: TradeSignal, equity_krw: Decimal, position_pct: Decimal
    ) -> None:
        """Emit decision and portfolio gauges."""

        DECISIONS.labels(action=signal.action.name, reason=signal.reason[:80]).inc()
        EQUITY_KRW.set(float(equity_krw))
        POSITION_PCT.set(float(position_pct))
