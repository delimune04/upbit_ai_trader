from __future__ import annotations

from decimal import Decimal

from core.assets.allocation import StableScoreAllocator
from core.assets.types import (
    AccountSnapshot,
    AssetClass,
    AssetSignal,
    BrokerName,
    CashBalance,
    Currency,
    Instrument,
)
from core.config import AllocationConfig


def instrument(symbol: str, asset_class: AssetClass, broker: BrokerName) -> Instrument:
    return Instrument(symbol=symbol, name=symbol, asset_class=asset_class, broker=broker)


def test_allocator_respects_cash_and_single_asset_caps() -> None:
    btc = instrument("KRW-BTC", AssetClass.CRYPTO, BrokerName.UPBIT)
    samsung = instrument("005930", AssetClass.DOMESTIC_STOCK, BrokerName.KIWOOM)
    allocator = StableScoreAllocator(
        AllocationConfig(
            max_single_asset_pct=Decimal("0.20"),
            min_cash_pct=Decimal("0.10"),
        )
    )

    plan = allocator.allocate(
        snapshots=[
            AccountSnapshot(
                broker=BrokerName.UPBIT,
                cash=[
                    CashBalance(
                        BrokerName.UPBIT, Currency.KRW, Decimal("1000000"), Decimal("1000000")
                    )
                ],
                total_equity_krw=Decimal("1000000"),
            )
        ],
        signals=[
            AssetSignal(btc, 0.9, 0.9, 0.05, 0.2, "test"),
            AssetSignal(samsung, 0.8, 0.9, 0.04, 0.2, "test"),
        ],
    )

    assert plan.cash_weight >= Decimal("0.10")
    assert all(target.weight <= Decimal("0.20") for target in plan.targets)


def test_allocator_stays_cash_when_confidence_low() -> None:
    btc = instrument("KRW-BTC", AssetClass.CRYPTO, BrokerName.UPBIT)

    plan = StableScoreAllocator(AllocationConfig(min_signal_confidence=0.7)).allocate(
        [AccountSnapshot(broker=BrokerName.UPBIT, total_equity_krw=Decimal("1000000"))],
        [AssetSignal(btc, 0.9, 0.2, 0.05, 0.2, "weak")],
    )

    assert plan.targets == []
    assert plan.cash_weight == Decimal("1")
