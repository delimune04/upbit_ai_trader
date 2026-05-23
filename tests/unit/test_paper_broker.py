from __future__ import annotations

from decimal import Decimal

import pytest

from core.venues.base import AssetClass, OrderRequest, OrderSide
from core.venues.paper_broker import PaperBroker


def _broker() -> PaperBroker:
    broker = PaperBroker(
        name="paper-crypto",
        asset_class=AssetClass.CRYPTO,
        currency="KRW",
        cash=Decimal("1000000"),
        fee_rate=Decimal("0.0005"),
    )
    broker.set_price("KRW-BTC", Decimal("50000000"))
    return broker


@pytest.mark.asyncio
async def test_buy_then_sell_updates_cash_and_position() -> None:
    broker = _broker()

    buy = await broker.place_order(
        OrderRequest("KRW-BTC", OrderSide.BUY, notional=Decimal("500000"))
    )
    assert buy.accepted is True
    snap = await broker.snapshot()
    assert snap.position_for("KRW-BTC") is not None
    assert snap.cash < Decimal("1000000")

    sell = await broker.place_order(OrderRequest("KRW-BTC", OrderSide.SELL))
    assert sell.accepted is True
    snap = await broker.snapshot()
    assert snap.position_for("KRW-BTC") is None


@pytest.mark.asyncio
async def test_buy_never_overdraws_cash() -> None:
    broker = _broker()

    await broker.place_order(OrderRequest("KRW-BTC", OrderSide.BUY, notional=Decimal("10000000")))
    snap = await broker.snapshot()

    assert snap.cash >= 0


@pytest.mark.asyncio
async def test_sell_without_position_rejected() -> None:
    broker = _broker()

    result = await broker.place_order(OrderRequest("KRW-BTC", OrderSide.SELL))

    assert result.accepted is False
    assert result.reason == "no_position"
