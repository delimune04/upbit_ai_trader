from __future__ import annotations

from decimal import Decimal

from core.assets.allocation import AllocationPlan
from core.assets.rebalancer import PortfolioRebalancer
from core.assets.types import (
    AccountSnapshot,
    AssetClass,
    BrokerName,
    Holding,
    Instrument,
    OrderSide,
    TargetWeight,
)
from core.config import AllocationConfig


def test_rebalancer_generates_buy_order_for_underweight_asset() -> None:
    btc = Instrument("KRW-BTC", "Bitcoin", AssetClass.CRYPTO, BrokerName.UPBIT)
    snapshot = AccountSnapshot(broker=BrokerName.UPBIT, total_equity_krw=Decimal("1000000"))
    allocation = AllocationPlan(
        [TargetWeight(btc, Decimal("0.20"), "test")], Decimal("0.80"), "test"
    )

    plan = PortfolioRebalancer(AllocationConfig(rebalance_band_pct=Decimal("0.03"))).plan(
        [snapshot], allocation
    )

    assert len(plan.orders) == 1
    assert plan.orders[0].side is OrderSide.BUY
    assert plan.orders[0].notional_krw == Decimal("200000")


def test_rebalancer_ignores_within_band() -> None:
    btc = Instrument("KRW-BTC", "Bitcoin", AssetClass.CRYPTO, BrokerName.UPBIT)
    snapshot = AccountSnapshot(
        broker=BrokerName.UPBIT,
        holdings=[
            Holding(
                instrument=btc,
                quantity=Decimal("1"),
                avg_price=Decimal("190000"),
                market_price=Decimal("190000"),
                value_krw=Decimal("190000"),
            )
        ],
        total_equity_krw=Decimal("1000000"),
    )
    allocation = AllocationPlan(
        [TargetWeight(btc, Decimal("0.20"), "test")], Decimal("0.80"), "test"
    )

    plan = PortfolioRebalancer(AllocationConfig(rebalance_band_pct=Decimal("0.03"))).plan(
        [snapshot], allocation
    )

    assert plan.orders == []
