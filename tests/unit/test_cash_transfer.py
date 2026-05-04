from __future__ import annotations

from decimal import Decimal

from core.assets.cash_transfer import CashTransferPlanner
from core.assets.types import AccountSnapshot, BrokerName, CashBalance, Currency
from core.config import AllocationConfig


def test_transfer_recommendation_requires_manual_approval() -> None:
    planner = CashTransferPlanner(
        AllocationConfig(
            transfer_recommendation_threshold_krw=Decimal("100000"),
            min_cash_pct=Decimal("0.10"),
        )
    )

    recommendations = planner.recommend(
        snapshots=[
            AccountSnapshot(
                broker=BrokerName.UPBIT,
                cash=[
                    CashBalance(
                        BrokerName.UPBIT, Currency.KRW, Decimal("1000000"), Decimal("1000000")
                    )
                ],
                total_equity_krw=Decimal("1000000"),
            ),
            AccountSnapshot(
                broker=BrokerName.KIWOOM,
                cash=[
                    CashBalance(
                        BrokerName.KIWOOM, Currency.KRW, Decimal("5000000"), Decimal("5000000")
                    )
                ],
                total_equity_krw=Decimal("5000000"),
            ),
        ],
        venue_scores={BrokerName.UPBIT: 0.9, BrokerName.KIWOOM: 0.2},
    )

    assert len(recommendations) == 1
    assert recommendations[0].source is BrokerName.KIWOOM
    assert recommendations[0].destination is BrokerName.UPBIT
    assert recommendations[0].requires_manual_approval is True
