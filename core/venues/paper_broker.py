from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

from core.venues.base import (
    AccountSnapshot,
    AssetClass,
    Broker,
    OrderRequest,
    OrderResult,
    OrderSide,
    Position,
    Quote,
)
from core.venues.calendar import is_market_open


class PaperBroker(Broker):
    """In-memory broker that simulates fills at the latest quote.

    Used for dry-run trading and as the test/backtest substrate. Fills are
    immediate at the provided (or last-seen) quote price, less a flat fee.
    """

    def __init__(
        self,
        name: str,
        asset_class: AssetClass,
        currency: str,
        cash: Decimal,
        fee_rate: Decimal = Decimal("0.0005"),
        respect_market_hours: bool = True,
    ) -> None:
        self.name = name
        self.asset_class = asset_class
        self.currency = currency
        self.fee_rate = fee_rate
        self.respect_market_hours = respect_market_hours
        self._cash = cash
        self._positions: dict[str, Position] = {}
        self._last_price: dict[str, Decimal] = {}

    def set_price(self, symbol: str, price: Decimal) -> None:
        """Seed/update the mark price used for quotes and fills."""

        self._last_price[symbol] = price

    def is_open(self, now: datetime | None = None) -> bool:
        if not self.respect_market_hours:
            return True
        return is_market_open(self.asset_class, now)

    async def get_quote(self, symbol: str) -> Quote:
        price = self._last_price.get(symbol)
        if price is None:
            raise RuntimeError(f"no price seeded for {symbol}")
        return Quote(symbol=symbol, price=price, currency=self.currency, asof=datetime.now(UTC))

    async def snapshot(self) -> AccountSnapshot:
        return AccountSnapshot(
            venue=self.name,
            asset_class=self.asset_class,
            currency=self.currency,
            cash=self._cash,
            positions=tuple(self._positions.values()),
        )

    async def place_order(self, request: OrderRequest, quote: Quote | None = None) -> OrderResult:
        price = quote.price if quote is not None else self._last_price.get(request.symbol)
        if price is None or price <= 0:
            return self._rejected(request, "no_price")

        if request.side is OrderSide.BUY:
            return self._fill_buy(request, price)
        return self._fill_sell(request, price)

    def _fill_buy(self, request: OrderRequest, price: Decimal) -> OrderResult:
        notional = request.notional or Decimal("0")
        affordable = self._cash / (Decimal("1") + self.fee_rate)
        notional = min(notional, affordable)
        if notional <= 0:
            return self._rejected(request, "insufficient_cash")

        quantity = notional / price
        fee = notional * self.fee_rate
        self._cash -= notional + fee
        existing = self._positions.get(request.symbol)
        if existing is None:
            self._positions[request.symbol] = Position(
                request.symbol, quantity, price, self.currency
            )
        else:
            new_qty = existing.quantity + quantity
            avg = (existing.quantity * existing.avg_price + notional) / new_qty
            self._positions[request.symbol] = Position(request.symbol, new_qty, avg, self.currency)
        return OrderResult(
            True, True, request.symbol, OrderSide.BUY, quantity, price, fee, request.reason
        )

    def _fill_sell(self, request: OrderRequest, price: Decimal) -> OrderResult:
        existing = self._positions.get(request.symbol)
        if existing is None or existing.quantity <= 0:
            return self._rejected(request, "no_position")
        quantity = min(request.quantity or existing.quantity, existing.quantity)
        if quantity <= 0:
            return self._rejected(request, "zero_quantity")

        gross = quantity * price
        fee = gross * self.fee_rate
        self._cash += gross - fee
        remaining = existing.quantity - quantity
        if remaining > 0:
            self._positions[request.symbol] = Position(
                request.symbol, remaining, existing.avg_price, self.currency
            )
        else:
            del self._positions[request.symbol]
        return OrderResult(
            True, True, request.symbol, OrderSide.SELL, quantity, price, fee, request.reason
        )

    def _rejected(self, request: OrderRequest, reason: str) -> OrderResult:
        return OrderResult(
            False,
            True,
            request.symbol,
            request.side,
            Decimal("0"),
            Decimal("0"),
            Decimal("0"),
            reason,
        )
