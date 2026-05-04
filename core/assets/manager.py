from __future__ import annotations

import asyncio
import json
import sqlite3
from dataclasses import asdict
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from loguru import logger

from core.assets.allocation import (
    AllocationPlan,
    StableScoreAllocator,
    default_watchlist,
    neutral_signal,
)
from core.assets.cash_transfer import CashTransferPlanner, CashTransferQueue
from core.assets.rebalancer import PortfolioRebalancer, RebalancePlan
from core.assets.types import (
    AccountSnapshot,
    AssetSignal,
    BrokerClient,
    BrokerName,
    Instrument,
    OrderTicket,
)


class MultiAssetStateStore:
    """SQLite state store for dashboard-ready multi-asset snapshots and plans."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def save_cycle(
        self,
        snapshots: list[AccountSnapshot],
        allocation: AllocationPlan,
        rebalance: RebalancePlan,
    ) -> None:
        """Persist one multi-asset management cycle."""

        created_at = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            for snapshot in snapshots:
                conn.execute(
                    """
                    INSERT INTO account_snapshots
                    (created_at, broker, total_equity_krw, cash_krw, payload_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        created_at,
                        snapshot.broker.value,
                        str(snapshot.total_equity_krw),
                        str(snapshot.cash_krw()),
                        json.dumps(self._snapshot_payload(snapshot), sort_keys=True),
                    ),
                )
            conn.execute(
                """
                INSERT INTO allocation_plans
                (created_at, cash_weight, reason, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                (
                    created_at,
                    str(allocation.cash_weight),
                    allocation.reason,
                    json.dumps(self._allocation_payload(allocation), sort_keys=True),
                ),
            )
            for order in rebalance.orders:
                conn.execute(
                    """
                    INSERT INTO rebalance_orders
                    (created_at, broker, symbol, side, notional_krw, status, reason, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        created_at,
                        order.instrument.broker.value,
                        order.instrument.symbol,
                        order.side.value,
                        str(order.notional_krw or Decimal("0")),
                        "DRY_RUN" if order.dry_run else "PENDING",
                        order.reason,
                        json.dumps(self._order_payload(order), sort_keys=True),
                    ),
                )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS account_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    broker TEXT NOT NULL,
                    total_equity_krw TEXT NOT NULL,
                    cash_krw TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS allocation_plans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    cash_weight TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS rebalance_orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    broker TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    notional_krw TEXT NOT NULL,
                    status TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """)

    @staticmethod
    def _snapshot_payload(snapshot: AccountSnapshot) -> dict[str, object]:
        return {
            "broker": snapshot.broker.value,
            "cash": [
                {
                    "broker": item.broker.value,
                    "currency": item.currency.value,
                    "available": str(item.available),
                    "total": str(item.total),
                }
                for item in snapshot.cash
            ],
            "holdings": [
                {
                    "symbol": holding.instrument.symbol,
                    "name": holding.instrument.name,
                    "asset_class": holding.instrument.asset_class.value,
                    "quantity": str(holding.quantity),
                    "avg_price": str(holding.avg_price),
                    "market_price": str(holding.market_price),
                    "value_krw": str(holding.value_krw),
                }
                for holding in snapshot.holdings
            ],
            "total_equity_krw": str(snapshot.total_equity_krw),
            "fetched_at": snapshot.fetched_at,
        }

    @staticmethod
    def _allocation_payload(allocation: AllocationPlan) -> dict[str, object]:
        return {
            "cash_weight": str(allocation.cash_weight),
            "targets": [
                {
                    "symbol": target.instrument.symbol,
                    "name": target.instrument.name,
                    "broker": target.instrument.broker.value,
                    "asset_class": target.instrument.asset_class.value,
                    "weight": str(target.weight),
                    "reason": target.reason,
                }
                for target in allocation.targets
            ],
        }

    @staticmethod
    def _order_payload(order: OrderTicket) -> dict[str, object]:
        payload = asdict(order)
        payload["instrument"] = {
            "symbol": order.instrument.symbol,
            "broker": order.instrument.broker.value,
            "asset_class": order.instrument.asset_class.value,
        }
        payload["side"] = order.side.value
        payload["order_type"] = order.order_type.value
        payload["notional_krw"] = str(order.notional_krw or Decimal("0"))
        payload["quantity"] = str(order.quantity) if order.quantity is not None else None
        return payload


class MultiAssetManager:
    """Coordinate broker snapshots, conservative allocation and dry-run rebalancing."""

    def __init__(
        self,
        brokers: dict[BrokerName, BrokerClient],
        allocator: StableScoreAllocator,
        rebalancer: PortfolioRebalancer,
        transfer_planner: CashTransferPlanner,
        transfer_queue: CashTransferQueue,
        state_store: MultiAssetStateStore,
        watchlist: list[Instrument] | None = None,
    ) -> None:
        self.brokers = brokers
        self.allocator = allocator
        self.rebalancer = rebalancer
        self.transfer_planner = transfer_planner
        self.transfer_queue = transfer_queue
        self.state_store = state_store
        self.watchlist = watchlist or default_watchlist()

    async def run_once(self, signals: list[AssetSignal] | None = None) -> RebalancePlan:
        """Run one full management cycle and return the resulting rebalance plan."""

        snapshots = await self._fetch_snapshots()
        cycle_signals = signals or [
            neutral_signal(instrument, "awaiting_history") for instrument in self.watchlist
        ]
        allocation = self.allocator.allocate(snapshots, cycle_signals)
        rebalance = self.rebalancer.plan(snapshots, allocation)
        self.state_store.save_cycle(snapshots, allocation, rebalance)
        for recommendation in self.transfer_planner.recommend(
            snapshots, self._venue_scores(cycle_signals)
        ):
            self.transfer_queue.enqueue(recommendation)
        return rebalance

    async def execute_plan(self, plan: RebalancePlan) -> list[dict[str, object]]:
        """Submit order tickets to the correct broker. Dry-run is controlled by tickets."""

        results = []
        for order in plan.orders:
            broker = self.brokers.get(order.instrument.broker)
            if broker is None:
                results.append(
                    {
                        "submitted": False,
                        "reason": "broker_missing",
                        "symbol": order.instrument.symbol,
                    }
                )
                continue
            results.append(await broker.submit_order(order))
        return results

    async def run_forever(self, interval_seconds: int) -> None:
        """Run allocation cycles indefinitely."""

        while True:
            try:
                plan = await self.run_once()
                await self.execute_plan(plan)
                logger.bind(order_count=len(plan.orders)).info("multi_asset_cycle")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.bind(error=str(exc)).exception("multi_asset_cycle_error")
            await asyncio.sleep(interval_seconds)

    async def _fetch_snapshots(self) -> list[AccountSnapshot]:
        snapshots = []
        for name, broker in self.brokers.items():
            try:
                snapshots.append(await broker.get_account_snapshot())
            except Exception as exc:
                logger.bind(broker=name.value, error=str(exc)).warning("snapshot_failed")
                snapshots.append(AccountSnapshot(broker=name))
        return snapshots

    @staticmethod
    def _venue_scores(signals: list[AssetSignal]) -> dict[BrokerName, float]:
        scores: dict[BrokerName, list[float]] = {}
        for signal in signals:
            if signal.score <= 0:
                continue
            scores.setdefault(signal.instrument.broker, []).append(signal.score * signal.confidence)
        return {broker: sum(values) / len(values) for broker, values in scores.items() if values}
