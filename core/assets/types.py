from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from typing import Protocol


class BrokerName(Enum):
    """Supported broker/exchange identifiers."""

    UPBIT = "upbit"
    KIWOOM = "kiwoom"
    MANUAL = "manual"


class AssetClass(Enum):
    """Portfolio asset buckets used by allocation limits."""

    CRYPTO = "crypto"
    DOMESTIC_STOCK = "domestic_stock"
    OVERSEAS_STOCK = "overseas_stock"
    CASH = "cash"


class Currency(Enum):
    """Currencies used by account balances."""

    KRW = "KRW"
    USD = "USD"
    BTC = "BTC"
    ETH = "ETH"


class OrderSide(Enum):
    """Normalized order side."""

    BUY = "buy"
    SELL = "sell"


class OrderType(Enum):
    """Normalized order type."""

    MARKET = "market"
    LIMIT = "limit"


@dataclass(frozen=True)
class Instrument:
    """Tradable instrument identity independent from broker-specific codes."""

    symbol: str
    name: str
    asset_class: AssetClass
    broker: BrokerName
    currency: Currency = Currency.KRW


@dataclass(frozen=True)
class CashBalance:
    """Cash balance reported by one venue."""

    broker: BrokerName
    currency: Currency
    available: Decimal
    total: Decimal


@dataclass(frozen=True)
class Holding:
    """Position holding with mark-to-market value in KRW."""

    instrument: Instrument
    quantity: Decimal
    avg_price: Decimal
    market_price: Decimal
    value_krw: Decimal
    unrealized_pnl_krw: Decimal = Decimal("0")


@dataclass(frozen=True)
class AccountSnapshot:
    """Unified account snapshot consumed by allocation and dashboard modules."""

    broker: BrokerName
    cash: list[CashBalance] = field(default_factory=list)
    holdings: list[Holding] = field(default_factory=list)
    total_equity_krw: Decimal = Decimal("0")
    fetched_at: str | None = None

    def cash_krw(self) -> Decimal:
        """Return available KRW cash for this account."""

        return sum(
            (item.available for item in self.cash if item.currency is Currency.KRW),
            Decimal("0"),
        )


@dataclass(frozen=True)
class MarketQuote:
    """Latest normalized market quote."""

    instrument: Instrument
    price: Decimal
    timestamp: str


@dataclass(frozen=True)
class OrderTicket:
    """Broker-independent order intent."""

    instrument: Instrument
    side: OrderSide
    order_type: OrderType
    quantity: Decimal | None = None
    notional_krw: Decimal | None = None
    limit_price: Decimal | None = None
    reason: str = ""
    dry_run: bool = True


@dataclass(frozen=True)
class AssetSignal:
    """Slow, conservative signal used by the portfolio allocator."""

    instrument: Instrument
    score: float
    confidence: float
    expected_return: float
    expected_vol: float
    reason: str


@dataclass(frozen=True)
class TargetWeight:
    """Desired portfolio weight for one instrument."""

    instrument: Instrument
    weight: Decimal
    reason: str


class BrokerClient(Protocol):
    """Minimal broker interface for multi-asset orchestration."""

    async def get_account_snapshot(self) -> AccountSnapshot:
        """Fetch a normalized account snapshot."""

    async def get_quote(self, instrument: Instrument) -> MarketQuote:
        """Fetch one normalized quote."""

    async def submit_order(self, ticket: OrderTicket) -> dict[str, object]:
        """Submit or dry-run an order ticket."""
