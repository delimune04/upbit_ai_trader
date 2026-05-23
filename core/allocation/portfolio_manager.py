from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal

from loguru import logger

from core.allocation.fx import FxConverter
from core.venues.base import Broker, OrderRequest, OrderResult, OrderSide, Quote


@dataclass(frozen=True)
class Venue:
    """A broker paired with the single symbol this system trades on it."""

    broker: Broker
    symbol: str
    min_order_base: Decimal = Decimal("0")


@dataclass(frozen=True)
class AggregateState:
    """Base-currency view of equity and exposure across all venues."""

    total_equity_base: Decimal
    cash_base: dict[str, Decimal] = field(default_factory=dict)
    position_base: dict[str, Decimal] = field(default_factory=dict)
    quotes: dict[str, Quote] = field(default_factory=dict)

    def current_weights(self) -> dict[str, float]:
        """Return each venue's risky-asset exposure as a fraction of total equity."""

        if self.total_equity_base <= 0:
            return dict.fromkeys(self.position_base, 0.0)
        return {
            venue: float(value / self.total_equity_base)
            for venue, value in self.position_base.items()
        }


class MultiVenuePortfolioManager:
    """Aggregate multi-venue equity and rebalance toward target weights.

    Target weights are fractions of total base-currency equity to hold as the
    risky asset at each venue. Orders only fire when a venue's market is open
    and the drift exceeds both the rebalance band and the venue's minimum order.
    """

    def __init__(
        self,
        venues: list[Venue],
        fx: FxConverter,
        rebalance_band: float = 0.02,
    ) -> None:
        self.venues = {venue.broker.name: venue for venue in venues}
        self.fx = fx
        self.rebalance_band = Decimal(str(rebalance_band))

    async def aggregate(self) -> AggregateState:
        """Snapshot every venue and value cash + positions in the base currency."""

        cash_base: dict[str, Decimal] = {}
        position_base: dict[str, Decimal] = {}
        quotes: dict[str, Quote] = {}
        total = Decimal("0")

        for name, venue in self.venues.items():
            snapshot = await venue.broker.snapshot()
            quote = await venue.broker.get_quote(venue.symbol)
            quotes[name] = quote

            cash = self.fx.to_base(snapshot.cash, snapshot.currency)
            cash_base[name] = cash
            total += cash

            position = snapshot.position_for(venue.symbol)
            value = Decimal("0")
            if position is not None:
                value = self.fx.to_base(position.market_value(quote.price), snapshot.currency)
            position_base[name] = value
            total += value

        return AggregateState(total, cash_base, position_base, quotes)

    async def rebalance(
        self, target_weights: dict[str, float], now: datetime | None = None
    ) -> list[OrderResult]:
        """Move each open venue toward its target weight; return submitted orders."""

        state = await self.aggregate()
        total = state.total_equity_base
        results: list[OrderResult] = []
        if total <= 0:
            return results

        for name, venue in self.venues.items():
            if not venue.broker.is_open(now):
                continue

            weight = max(0.0, target_weights.get(name, 0.0))
            target_base = total * Decimal(str(weight))
            current_base = state.position_base.get(name, Decimal("0"))
            diff_base = target_base - current_base

            threshold = max(venue.min_order_base, total * self.rebalance_band)
            if abs(diff_base) < threshold:
                continue

            quote = state.quotes[name]
            currency = quote.currency
            if diff_base > 0:
                notional_local = self.fx.from_base(diff_base, currency)
                request = OrderRequest(
                    symbol=venue.symbol,
                    side=OrderSide.BUY,
                    notional=notional_local,
                    reason="rebalance_buy",
                )
            else:
                quantity = self.fx.from_base(-diff_base, currency) / quote.price
                request = OrderRequest(
                    symbol=venue.symbol,
                    side=OrderSide.SELL,
                    quantity=quantity,
                    reason="rebalance_sell",
                )

            result = await venue.broker.place_order(request, quote)
            logger.bind(
                venue=name,
                side=request.side.value,
                accepted=result.accepted,
                reason=result.reason,
            ).info("rebalance_order")
            results.append(result)

        return results
