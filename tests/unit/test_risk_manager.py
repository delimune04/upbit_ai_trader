from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

from core.config import RiskConfig
from core.strategy.risk_manager import RiskManager


def test_position_size_caps_at_config_and_cash() -> None:
    manager = RiskManager(RiskConfig(max_position_pct=Decimal("0.30")))

    assert manager.cap_position_size(2.0) == 0.30
    assert (
        manager.cap_position_size(0.5, cash_krw=Decimal("100"), equity_krw=Decimal("1000")) == 0.10
    )


def test_drawdown_kill_switch_triggers() -> None:
    manager = RiskManager(RiskConfig(max_daily_drawdown=Decimal("0.05")))
    now = datetime(2026, 5, 4, tzinfo=UTC)
    manager.record_equity(Decimal("1000"), now)

    assert manager.is_in_kill_switch(Decimal("940")) is True


def test_api_error_rate_triggers_kill_switch() -> None:
    manager = RiskManager(RiskConfig(max_api_errors_per_minute=2))
    now = datetime(2026, 5, 4, tzinfo=UTC)
    manager.record_api_error(now)
    manager.record_api_error(now + timedelta(seconds=1))
    manager.record_api_error(now + timedelta(seconds=2))

    assert manager.is_in_kill_switch() is True


def test_min_order_boundary() -> None:
    manager = RiskManager(RiskConfig(min_order_krw=Decimal("5000")))

    assert manager.validate_order_notional(Decimal("4999.99")) is False
    assert manager.validate_order_notional(Decimal("5000")) is True
