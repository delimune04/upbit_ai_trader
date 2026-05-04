from __future__ import annotations

import asyncio
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path


@dataclass(frozen=True)
class Position:
    """Current spot position in the traded asset."""

    market: str
    quantity: Decimal
    avg_price_krw: Decimal


@dataclass(frozen=True)
class Fill:
    """Order fill persisted to the portfolio database."""

    market: str
    side: str
    price_krw: Decimal
    quantity: Decimal
    fee_krw: Decimal
    reason: str
    created_at: datetime


class Portfolio:
    """SQLite WAL-backed portfolio state for positions, fills and PnL."""

    def __init__(
        self,
        db_path: str | Path,
        market: str,
        cash_krw: Decimal = Decimal("0"),
        position: Position | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.market = market
        self._cash_krw = cash_krw
        self._position = position
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @classmethod
    def load_or_create(cls, db_path: str | Path, market: str) -> Portfolio:
        """Create schema and return an in-memory view initialized from latest snapshots."""

        portfolio = cls(db_path=db_path, market=market)
        portfolio._load_snapshot()
        return portfolio

    @property
    def cash_krw(self) -> Decimal:
        """Return available KRW cash tracked by the portfolio."""

        return self._cash_krw

    @property
    def position(self) -> Position | None:
        """Return the currently tracked spot position."""

        return self._position

    @property
    def equity_krw(self) -> Decimal:
        """Return conservative equity using average cost for open position valuation."""

        if self._position is None:
            return self._cash_krw
        return self._cash_krw + self._position.quantity * self._position.avg_price_krw

    @property
    def position_pct(self) -> Decimal:
        """Return current position value divided by total equity."""

        if self._position is None or self.equity_krw <= 0:
            return Decimal("0")
        return (self._position.quantity * self._position.avg_price_krw) / self.equity_krw

    def has_position(self) -> bool:
        """Return whether a non-zero position is tracked."""

        return self._position is not None and self._position.quantity > 0

    async def record_fill(self, fill: Fill) -> None:
        """Persist a fill and update the in-memory position view."""

        await asyncio.to_thread(self._record_fill_sync, fill)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS fills (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    market TEXT NOT NULL,
                    side TEXT NOT NULL,
                    price_krw TEXT NOT NULL,
                    quantity TEXT NOT NULL,
                    fee_krw TEXT NOT NULL,
                    reason TEXT NOT NULL
                )
                """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS portfolio_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    market TEXT NOT NULL,
                    cash_krw TEXT NOT NULL,
                    quantity TEXT NOT NULL,
                    avg_price_krw TEXT NOT NULL
                )
                """)

    def _load_snapshot(self) -> None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT cash_krw, quantity, avg_price_krw
                FROM portfolio_snapshots
                WHERE market = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (self.market,),
            ).fetchone()
        if row is None:
            return
        self._cash_krw = Decimal(row[0])
        quantity = Decimal(row[1])
        avg_price = Decimal(row[2])
        self._position = Position(self.market, quantity, avg_price) if quantity > 0 else None

    def _record_fill_sync(self, fill: Fill) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO fills (created_at, market, side, price_krw, quantity, fee_krw, reason)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fill.created_at.astimezone(UTC).isoformat(),
                    fill.market,
                    fill.side,
                    str(fill.price_krw),
                    str(fill.quantity),
                    str(fill.fee_krw),
                    fill.reason,
                ),
            )
            self._apply_fill(fill)
            conn.execute(
                """
                INSERT INTO portfolio_snapshots
                (created_at, market, cash_krw, quantity, avg_price_krw)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(UTC).isoformat(),
                    self.market,
                    str(self._cash_krw),
                    str(self._position.quantity if self._position else Decimal("0")),
                    str(self._position.avg_price_krw if self._position else Decimal("0")),
                ),
            )

    def _apply_fill(self, fill: Fill) -> None:
        gross = fill.price_krw * fill.quantity
        if fill.side == "bid":
            self._cash_krw -= gross + fill.fee_krw
            if self._position is None:
                self._position = Position(fill.market, fill.quantity, fill.price_krw)
                return
            old_value = self._position.quantity * self._position.avg_price_krw
            new_qty = self._position.quantity + fill.quantity
            avg_price = (old_value + gross) / new_qty
            self._position = Position(fill.market, new_qty, avg_price)
        elif fill.side == "ask" and self._position is not None:
            sell_qty = min(fill.quantity, self._position.quantity)
            self._cash_krw += fill.price_krw * sell_qty - fill.fee_krw
            remaining = self._position.quantity - sell_qty
            self._position = (
                Position(fill.market, remaining, self._position.avg_price_krw)
                if remaining > 0
                else None
            )
