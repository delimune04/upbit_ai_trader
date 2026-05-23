from __future__ import annotations

from decimal import Decimal

import pytest

from core.allocation.fx import FxConverter
from core.allocation.portfolio_manager import MultiVenuePortfolioManager, Venue
from core.venues.base import AssetClass
from core.venues.paper_broker import PaperBroker


def _setup() -> MultiVenuePortfolioManager:
    crypto = PaperBroker(
        "upbit", AssetClass.CRYPTO, "KRW", Decimal("1000000"), respect_market_hours=False
    )
    crypto.set_price("KRW-BTC", Decimal("50000000"))
    us = PaperBroker(
        "kis_us", AssetClass.US_STOCK, "USD", Decimal("1000"), respect_market_hours=False
    )
    us.set_price("AAPL", Decimal("200"))

    fx = FxConverter("KRW", {"USD": Decimal("1300")})
    return MultiVenuePortfolioManager(
        [Venue(crypto, "KRW-BTC"), Venue(us, "AAPL")], fx, rebalance_band=0.01
    )


@pytest.mark.asyncio
async def test_aggregate_values_all_venues_in_base_currency() -> None:
    manager = _setup()

    state = await manager.aggregate()

    # 1,000,000 KRW + 1,000 USD * 1,300 = 2,300,000 KRW.
    assert state.total_equity_base == Decimal("2300000")


@pytest.mark.asyncio
async def test_rebalance_moves_weights_toward_target() -> None:
    manager = _setup()

    results = await manager.rebalance({"upbit": 0.4, "kis_us": 0.3})

    assert all(r.accepted for r in results)
    state = await manager.aggregate()
    weights = state.current_weights()
    assert weights["upbit"] == pytest.approx(0.4, abs=0.02)
    assert weights["kis_us"] == pytest.approx(0.3, abs=0.02)


@pytest.mark.asyncio
async def test_rebalance_sells_down_overweight_venue() -> None:
    manager = _setup()
    await manager.rebalance({"upbit": 0.6, "kis_us": 0.0})

    # Now cut crypto target; manager must sell to reduce exposure.
    results = await manager.rebalance({"upbit": 0.1, "kis_us": 0.0})

    assert any(r.side.value == "sell" and r.accepted for r in results)
    weights = (await manager.aggregate()).current_weights()
    assert weights["upbit"] == pytest.approx(0.1, abs=0.02)
