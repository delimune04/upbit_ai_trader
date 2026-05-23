from __future__ import annotations

from core.allocation.allocator import (
    AllocationConfig,
    SignalRiskBudgetAllocator,
    VenueSignal,
)
from core.venues.base import AssetClass


def _signal(venue: str, asset_class: AssetClass, direction: float, conf: float) -> VenueSignal:
    return VenueSignal(
        venue=venue,
        asset_class=asset_class,
        symbol=f"{venue}-SYM",
        direction=direction,
        confidence=conf,
        expected_vol=1.0,
    )


def test_weights_respect_gross_exposure_budget() -> None:
    allocator = SignalRiskBudgetAllocator(AllocationConfig(max_gross_exposure=0.6))
    signals = [
        _signal("upbit", AssetClass.CRYPTO, 0.9, 0.9),
        _signal("kis_kr", AssetClass.KR_STOCK, 0.8, 0.8),
        _signal("kis_us", AssetClass.US_STOCK, 0.7, 0.7),
    ]

    weights = allocator.allocate(signals)

    assert sum(weights.values()) <= 0.6 + 1e-9
    assert all(w >= 0 for w in weights.values())


def test_closed_market_gets_zero_weight() -> None:
    allocator = SignalRiskBudgetAllocator()
    signals = [
        _signal("upbit", AssetClass.CRYPTO, 0.9, 0.9),
        _signal("kis_us", AssetClass.US_STOCK, 0.9, 0.9),
    ]

    weights = allocator.allocate(signals, open_map={"upbit": True, "kis_us": False})

    assert weights["kis_us"] == 0.0
    assert weights["upbit"] > 0.0


def test_bearish_signals_allocate_nothing() -> None:
    allocator = SignalRiskBudgetAllocator()
    signals = [_signal("upbit", AssetClass.CRYPTO, -0.5, 0.9)]

    weights = allocator.allocate(signals)

    assert weights["upbit"] == 0.0


def test_per_venue_cap_enforced() -> None:
    allocator = SignalRiskBudgetAllocator(
        AllocationConfig(max_gross_exposure=0.95, per_venue_cap=0.2)
    )
    signals = [_signal("upbit", AssetClass.CRYPTO, 1.0, 1.0)]

    weights = allocator.allocate(signals)

    assert weights["upbit"] <= 0.2 + 1e-9
