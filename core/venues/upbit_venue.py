from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

from loguru import logger

from core.execution.upbit_client import OrderRequest as UpbitOrderRequest
from core.execution.upbit_client import UpbitClient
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
from core.venues.paper_broker import PaperBroker


class UpbitBroker(Broker):
    """Broker adapter for Upbit spot crypto (KRW), with dry-run paper execution.

    Market data is always live. In dry-run, balances and fills are simulated by
    an internal paper book so the multi-venue manager behaves identically to
    live without touching real funds.
    """

    asset_class = AssetClass.CRYPTO
    currency = "KRW"

    def __init__(
        self,
        client: UpbitClient,
        market: str = "KRW-BTC",
        fee_rate: Decimal = Decimal("0.0005"),
        dry_run: bool = True,
        paper_cash: Decimal = Decimal("0"),
        name: str = "upbit",
    ) -> None:
        self.client = client
        self.market = market
        self.fee_rate = fee_rate
        self.dry_run = dry_run
        self.name = name
        self._base_asset = market.split("-")[-1]
        self._paper = (
            PaperBroker(
                name, AssetClass.CRYPTO, "KRW", paper_cash, fee_rate, respect_market_hours=False
            )
            if dry_run
            else None
        )

    def is_open(self, now: datetime | None = None) -> bool:
        return True

    async def get_quote(self, symbol: str) -> Quote:
        ticker = await self.client.get_ticker(symbol)
        price = Decimal(str(ticker["trade_price"]))
        if self._paper is not None:
            self._paper.set_price(symbol, price)
        return Quote(symbol=symbol, price=price, currency="KRW", asof=datetime.now(UTC))

    async def snapshot(self) -> AccountSnapshot:
        if self._paper is not None:
            return await self._paper.snapshot()

        balances = await self.client.get_balances()
        cash = Decimal("0")
        positions: list[Position] = []
        for entry in balances:
            currency = str(entry.get("currency"))
            balance = Decimal(str(entry.get("balance", "0")))
            if currency == "KRW":
                cash = balance
            elif currency == self._base_asset and balance > 0:
                positions.append(
                    Position(
                        symbol=self.market,
                        quantity=balance,
                        avg_price=Decimal(str(entry.get("avg_buy_price", "0"))),
                        currency="KRW",
                    )
                )
        return AccountSnapshot(self.name, AssetClass.CRYPTO, "KRW", cash, tuple(positions))

    async def place_order(self, request: OrderRequest, quote: Quote | None = None) -> OrderResult:
        if self._paper is not None:
            quote = quote or await self.get_quote(request.symbol)
            return await self._paper.place_order(request, quote)

        quote = quote or await self.get_quote(request.symbol)
        if request.side is OrderSide.BUY:
            notional = request.notional or Decimal("0")
            response = await self.client.create_order(
                UpbitOrderRequest(market=self.market, side="bid", ord_type="price", price=notional)
            )
            filled = notional / quote.price if quote.price > 0 else Decimal("0")
        else:
            quantity = request.quantity or Decimal("0")
            response = await self.client.create_order(
                UpbitOrderRequest(
                    market=self.market, side="ask", ord_type="market", volume=quantity
                )
            )
            filled = quantity
        logger.bind(venue=self.name, side=request.side.value).info("upbit_live_order")
        return OrderResult(
            accepted=bool(response),
            dry_run=False,
            symbol=request.symbol,
            side=request.side,
            filled_quantity=filled,
            price=quote.price,
            fee=filled * quote.price * self.fee_rate,
            reason=request.reason,
        )
