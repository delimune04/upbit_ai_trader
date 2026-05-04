from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

from core.assets.types import (
    AccountSnapshot,
    AssetClass,
    BrokerName,
    CashBalance,
    Currency,
    Holding,
    Instrument,
    MarketQuote,
    OrderSide,
    OrderTicket,
    OrderType,
)
from core.execution.upbit_client import OrderRequest, UpbitClient


class UpbitBrokerAdapter:
    """BrokerClient adapter that exposes Upbit crypto holdings in the multi-asset layer."""

    def __init__(self, client: UpbitClient, markets: tuple[str, ...], dry_run: bool = True) -> None:
        self.client = client
        self.markets = markets
        self.dry_run = dry_run

    async def get_account_snapshot(self) -> AccountSnapshot:
        """Fetch Upbit balances and mark configured crypto holdings to KRW."""

        balances = await self.client.get_balances()
        cash = []
        holdings = []
        krw_total = Decimal("0")
        balance_by_currency = {str(item.get("currency")): item for item in balances}

        krw_item = balance_by_currency.get("KRW")
        if krw_item is not None:
            available = Decimal(str(krw_item.get("balance", "0")))
            locked = Decimal(str(krw_item.get("locked", "0")))
            cash.append(CashBalance(BrokerName.UPBIT, Currency.KRW, available, available + locked))
            krw_total += available + locked

        for market in self.markets:
            quote = await self.client.get_ticker(market)
            price = Decimal(str(quote["trade_price"]))
            currency = market.split("-")[-1]
            item = balance_by_currency.get(currency)
            if item is None:
                continue
            quantity = Decimal(str(item.get("balance", "0"))) + Decimal(
                str(item.get("locked", "0"))
            )
            if quantity <= 0:
                continue
            value = quantity * price
            holdings.append(
                Holding(
                    instrument=self._instrument_for_market(market),
                    quantity=quantity,
                    avg_price=Decimal(str(item.get("avg_buy_price", "0"))),
                    market_price=price,
                    value_krw=value,
                )
            )
            krw_total += value

        return AccountSnapshot(
            broker=BrokerName.UPBIT,
            cash=cash,
            holdings=holdings,
            total_equity_krw=krw_total,
            fetched_at=datetime.now(UTC).isoformat(),
        )

    async def get_quote(self, instrument: Instrument) -> MarketQuote:
        """Fetch a KRW crypto quote from Upbit."""

        data = await self.client.get_ticker(instrument.symbol)
        return MarketQuote(
            instrument=instrument,
            price=Decimal(str(data["trade_price"])),
            timestamp=datetime.now(UTC).isoformat(),
        )

    async def submit_order(self, ticket: OrderTicket) -> dict[str, object]:
        """Submit or dry-run a normalized crypto order ticket."""

        if ticket.dry_run or self.dry_run:
            return {"dry_run": True, "ticket": ticket}
        if ticket.side is OrderSide.BUY:
            return await self.client.create_order(
                OrderRequest(
                    market=ticket.instrument.symbol,
                    side="bid",
                    ord_type="price",
                    price=ticket.notional_krw or Decimal("0"),
                )
            )
        return await self.client.create_order(
            OrderRequest(
                market=ticket.instrument.symbol,
                side="ask",
                ord_type="market",
                volume=ticket.quantity or Decimal("0"),
            )
        )

    @staticmethod
    def _instrument_for_market(market: str) -> Instrument:
        currency = market.split("-")[-1]
        return Instrument(
            symbol=market,
            name=currency,
            asset_class=AssetClass.CRYPTO,
            broker=BrokerName.UPBIT,
            currency=Currency.KRW,
        )


def crypto_order_type_for_side(side: OrderSide) -> OrderType:
    """Return the Upbit-compatible order type for a normalized side."""

    return OrderType.MARKET
