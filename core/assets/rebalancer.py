from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from core.assets.allocation import AllocationPlan
from core.assets.types import (
    AccountSnapshot,
    AssetClass,
    BrokerName,
    Instrument,
    OrderSide,
    OrderTicket,
    OrderType,
)
from core.config import AllocationConfig


@dataclass(frozen=True)
class RebalancePlan:
    """Order tickets needed to move current holdings toward target weights."""

    orders: list[OrderTicket]
    total_equity_krw: Decimal
    reason: str


class PortfolioRebalancer:
    """Translate target weights into bounded broker order tickets."""

    def __init__(self, config: AllocationConfig, dry_run: bool = True) -> None:
        self.config = config
        self.dry_run = dry_run

    def plan(self, snapshots: list[AccountSnapshot], allocation: AllocationPlan) -> RebalancePlan:
        """Create order intents when current and target weights differ by the rebalance band."""

        total_equity = sum((snapshot.total_equity_krw for snapshot in snapshots), Decimal("0"))
        if total_equity <= 0:
            return RebalancePlan([], Decimal("0"), "no_equity")

        current_values = self._current_values(snapshots)
        instruments = set(current_values) | {target.instrument for target in allocation.targets}
        orders: list[OrderTicket] = []

        for instrument in instruments:
            current_weight = current_values.get(instrument, Decimal("0")) / total_equity
            target_weight = allocation.weight_for(instrument)
            diff = target_weight - current_weight
            if abs(diff) < self.config.rebalance_band_pct:
                continue
            notional = (abs(diff) * total_equity).quantize(Decimal("1"))
            if notional <= 0:
                continue
            orders.append(
                OrderTicket(
                    instrument=instrument,
                    side=OrderSide.BUY if diff > 0 else OrderSide.SELL,
                    order_type=OrderType.MARKET,
                    notional_krw=notional if diff > 0 else None,
                    quantity=None,
                    reason=f"rebalance_to_{target_weight}",
                    dry_run=self.dry_run,
                )
            )

        return RebalancePlan(orders=orders, total_equity_krw=total_equity, reason=allocation.reason)

    @staticmethod
    def _current_values(snapshots: list[AccountSnapshot]) -> dict[Instrument, Decimal]:
        values: dict[Instrument, Decimal] = {}
        for snapshot in snapshots:
            for holding in snapshot.holdings:
                values[holding.instrument] = (
                    values.get(holding.instrument, Decimal("0")) + holding.value_krw
                )
        return values


def broker_for_asset_class(asset_class: AssetClass) -> BrokerName:
    """Return the default broker for one asset class."""

    if asset_class is AssetClass.CRYPTO:
        return BrokerName.UPBIT
    return BrokerName.KIWOOM
