from __future__ import annotations

from decimal import Decimal

import pytest

from core.venues.base import AssetClass, OrderRequest, OrderSide
from core.venues.kis_venue import KisConfig, KisDomesticBroker, KisOverseasBroker
from core.venues.upbit_venue import UpbitBroker


class FakeUpbitClient:
    def __init__(self, price: float) -> None:
        self.price = price
        self.created: list[object] = []

    async def get_ticker(self, market: str) -> dict[str, object]:
        return {"trade_price": self.price}

    async def get_balances(self) -> list[dict[str, object]]:
        return [{"currency": "KRW", "balance": "1000000"}]


@pytest.mark.asyncio
async def test_upbit_dry_run_uses_paper_book_with_live_price() -> None:
    broker = UpbitBroker(
        client=FakeUpbitClient(50_000_000),  # type: ignore[arg-type]
        market="KRW-BTC",
        dry_run=True,
        paper_cash=Decimal("1000000"),
    )

    quote = await broker.get_quote("KRW-BTC")
    assert quote.price == Decimal("50000000")

    result = await broker.place_order(
        OrderRequest("KRW-BTC", OrderSide.BUY, notional=Decimal("500000"))
    )
    assert result.accepted is True and result.dry_run is True
    snap = await broker.snapshot()
    assert snap.position_for("KRW-BTC") is not None
    assert broker.is_open() is True


@pytest.mark.asyncio
async def test_kis_domestic_dry_run_paper_fill() -> None:
    broker = KisDomesticBroker(
        KisConfig(app_key="k", app_secret="s", account_no="00000000"),
        dry_run=True,
        paper_cash=Decimal("2000000"),
    )
    broker.set_price("005930", Decimal("70000"))

    assert broker.asset_class is AssetClass.KR_STOCK
    assert broker.currency == "KRW"

    result = await broker.place_order(
        OrderRequest("005930", OrderSide.BUY, notional=Decimal("700000"))
    )
    assert result.accepted is True
    snap = await broker.snapshot()
    position = snap.position_for("005930")
    assert position is not None and position.quantity == pytest.approx(10, abs=0.1)


@pytest.mark.asyncio
async def test_kis_overseas_currency_and_class() -> None:
    broker = KisOverseasBroker(
        KisConfig(app_key="k", app_secret="s", account_no="00000000"),
        exchange="NAS",
        dry_run=True,
        paper_cash=Decimal("10000"),
    )
    broker.set_price("AAPL", Decimal("200"))

    assert broker.asset_class is AssetClass.US_STOCK
    assert broker.currency == "USD"

    result = await broker.place_order(OrderRequest("AAPL", OrderSide.BUY, notional=Decimal("2000")))
    assert result.accepted is True
