from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import Enum


class AssetClass(Enum):
    """Tradable asset classes spanning the venues this system manages."""

    CRYPTO = "crypto"
    KR_STOCK = "kr_stock"
    US_STOCK = "us_stock"


class OrderSide(Enum):
    """Order direction; this system trades long-only spot/cash positions."""

    BUY = "buy"
    SELL = "sell"


@dataclass(frozen=True)
class Quote:
    """Latest tradable price for one symbol in its native currency."""

    symbol: str
    price: Decimal
    currency: str
    asof: datetime


@dataclass(frozen=True)
class Position:
    """An open position held at a venue, valued in the venue's currency."""

    symbol: str
    quantity: Decimal
    avg_price: Decimal
    currency: str

    def market_value(self, price: Decimal) -> Decimal:
        """Return the position value at a given mark price."""

        return self.quantity * price


@dataclass(frozen=True)
class AccountSnapshot:
    """Point-in-time cash and positions for one venue, in its native currency."""

    venue: str
    asset_class: AssetClass
    currency: str
    cash: Decimal
    positions: tuple[Position, ...] = ()

    def position_for(self, symbol: str) -> Position | None:
        """Return the held position for a symbol, if any."""

        for position in self.positions:
            if position.symbol == symbol:
                return position
        return None


@dataclass(frozen=True)
class OrderRequest:
    """A venue-agnostic order. BUY uses ``notional`` (cash); SELL uses ``quantity``."""

    symbol: str
    side: OrderSide
    notional: Decimal | None = None
    quantity: Decimal | None = None
    reason: str = ""


@dataclass(frozen=True)
class OrderResult:
    """Outcome of an order submission, including dry-run fills."""

    accepted: bool
    dry_run: bool
    symbol: str
    side: OrderSide
    filled_quantity: Decimal
    price: Decimal
    fee: Decimal
    reason: str = ""


class Broker(ABC):
    """Async interface every venue adapter implements for the portfolio manager."""

    name: str
    asset_class: AssetClass
    currency: str
    fee_rate: Decimal

    @abstractmethod
    async def get_quote(self, symbol: str) -> Quote:
        """Return the latest tradable quote for a symbol."""

    @abstractmethod
    async def snapshot(self) -> AccountSnapshot:
        """Return current cash and positions for this venue."""

    @abstractmethod
    async def place_order(self, request: OrderRequest, quote: Quote | None = None) -> OrderResult:
        """Submit an order; implementations must honor their own dry-run flag."""

    @abstractmethod
    def is_open(self, now: datetime | None = None) -> bool:
        """Return whether this venue's market is currently tradable."""
