from __future__ import annotations

from decimal import Decimal

import pytest

from core.allocation.allocator import SignalRiskBudgetAllocator, VenueSignal
from core.allocation.fx import FxConverter
from core.allocation.orchestrator import AssetManager
from core.allocation.portfolio_manager import MultiVenuePortfolioManager, Venue
from core.config import RiskConfig
from core.strategy.risk_manager import RiskManager
from core.venues.base import AssetClass
from core.venues.paper_broker import PaperBroker


class StaticSignals:
    def __init__(self, signals: list[VenueSignal]) -> None:
        self._signals = signals

    async def get_signals(self) -> list[VenueSignal]:
        return self._signals


def _manager() -> MultiVenuePortfolioManager:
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
async def test_run_once_allocates_from_signals() -> None:
    manager = _manager()
    signals = [
        VenueSignal("upbit", AssetClass.CRYPTO, "KRW-BTC", 0.8, 0.9),
        VenueSignal("kis_us", AssetClass.US_STOCK, "AAPL", 0.6, 0.7),
    ]
    asset_manager = AssetManager(manager, SignalRiskBudgetAllocator(), StaticSignals(signals))

    results = await asset_manager.run_once()

    assert any(r.accepted for r in results)
    weights = (await manager.aggregate()).current_weights()
    assert weights["upbit"] > 0


@pytest.mark.asyncio
async def test_kill_switch_forces_de_risk_to_cash() -> None:
    manager = _manager()
    signals = [VenueSignal("upbit", AssetClass.CRYPTO, "KRW-BTC", 0.9, 0.9)]
    allocator = SignalRiskBudgetAllocator()

    # First build a position with the kill switch off.
    risk = RiskManager(RiskConfig())
    asset_manager = AssetManager(manager, allocator, StaticSignals(signals), risk=risk)
    await asset_manager.run_once()
    assert (await manager.aggregate()).current_weights()["upbit"] > 0

    # Trip the kill switch: next cycle must sell everything down to cash.
    risk.set_manual_kill_switch(True)
    await asset_manager.run_once()

    assert (await manager.aggregate()).current_weights()["upbit"] == pytest.approx(0.0, abs=1e-9)
