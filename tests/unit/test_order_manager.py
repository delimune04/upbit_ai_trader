from __future__ import annotations

from decimal import Decimal

import pytest

from core.config import RiskConfig
from core.execution.order_manager import OrderManager
from core.execution.portfolio import Portfolio
from core.strategy.decision_engine import Action, TradeSignal
from core.strategy.risk_manager import RiskManager


def _portfolio(tmp_path, cash: Decimal) -> Portfolio:
    return Portfolio(db_path=tmp_path / "p.sqlite3", market="KRW-BTC", cash_krw=cash)


@pytest.mark.asyncio
async def test_dry_run_long_never_drives_cash_negative(tmp_path) -> None:
    portfolio = _portfolio(tmp_path, Decimal("100000"))
    manager = OrderManager(
        client=None,  # type: ignore[arg-type]
        portfolio=portfolio,
        risk_manager=RiskManager(RiskConfig(fee_rate=Decimal("0.0005"))),
        dry_run=True,
    )

    # Request the entire balance; the fee reservation must keep cash non-negative.
    result = await manager.execute(
        TradeSignal(Action.LONG, 1.0, "test", {}), last_price_krw=Decimal("50000")
    )

    assert result.submitted is True
    assert portfolio.cash_krw >= 0


@pytest.mark.asyncio
async def test_long_below_min_order_is_rejected(tmp_path) -> None:
    portfolio = _portfolio(tmp_path, Decimal("100000"))
    manager = OrderManager(
        client=None,  # type: ignore[arg-type]
        portfolio=portfolio,
        risk_manager=RiskManager(RiskConfig(min_order_krw=Decimal("5000"))),
        dry_run=True,
    )

    result = await manager.execute(
        TradeSignal(Action.LONG, 0.01, "tiny", {}), last_price_krw=Decimal("50000")
    )

    assert result.submitted is False
    assert result.reason == "below_min_order"
