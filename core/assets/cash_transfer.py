from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from core.assets.types import AccountSnapshot, BrokerName
from core.config import AllocationConfig


@dataclass(frozen=True)
class TransferRecommendation:
    """Manual-approval cash movement recommendation between venues."""

    source: BrokerName
    destination: BrokerName
    amount_krw: Decimal
    reason: str
    requires_manual_approval: bool = True


class CashTransferPlanner:
    """Suggest cash moves without directly initiating bank/securities transfers."""

    def __init__(self, config: AllocationConfig) -> None:
        self.config = config

    def recommend(
        self,
        snapshots: list[AccountSnapshot],
        venue_scores: dict[BrokerName, float],
    ) -> list[TransferRecommendation]:
        """Recommend moving idle cash toward the venue with the better opportunity score."""

        by_broker = {snapshot.broker: snapshot for snapshot in snapshots}
        if len(by_broker) < 2:
            return []
        ranked = sorted(venue_scores.items(), key=lambda item: item[1], reverse=True)
        if len(ranked) < 2 or ranked[0][1] <= ranked[-1][1] + 0.10:
            return []

        destination = ranked[0][0]
        source = ranked[-1][0]
        source_snapshot = by_broker.get(source)
        if source_snapshot is None:
            return []

        source_cash = source_snapshot.cash_krw()
        total_equity = sum((snapshot.total_equity_krw for snapshot in snapshots), Decimal("0"))
        reserve = total_equity * self.config.min_cash_pct
        movable = max(
            Decimal("0"), source_cash - reserve / max(Decimal(len(by_broker)), Decimal("1"))
        )
        amount = min(movable, total_equity * Decimal("0.05")).quantize(Decimal("1"))
        if amount < self.config.transfer_recommendation_threshold_krw:
            return []

        return [
            TransferRecommendation(
                source=source,
                destination=destination,
                amount_krw=amount,
                reason=f"venue_score_gap:{ranked[0][1]:.2f}>{ranked[-1][1]:.2f}",
                requires_manual_approval=True,
            )
        ]


class CashTransferQueue:
    """SQLite queue for transfer recommendations and manual approval tracking."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def enqueue(self, recommendation: TransferRecommendation) -> int:
        """Persist a recommendation and return its row id."""

        payload = asdict(recommendation)
        payload["source"] = recommendation.source.value
        payload["destination"] = recommendation.destination.value
        payload["amount_krw"] = str(recommendation.amount_krw)
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO transfer_recommendations
                (created_at, source, destination, amount_krw, status, reason, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(UTC).isoformat(),
                    recommendation.source.value,
                    recommendation.destination.value,
                    str(recommendation.amount_krw),
                    "PENDING_APPROVAL",
                    recommendation.reason,
                    json.dumps(payload, sort_keys=True),
                ),
            )
            return int(cursor.lastrowid)

    def list_pending(self) -> list[dict[str, object]]:
        """Return pending transfer recommendations for dashboards and review."""

        with self._connect() as conn:
            rows = conn.execute("""
                SELECT id, created_at, source, destination, amount_krw, status, reason
                FROM transfer_recommendations
                WHERE status = 'PENDING_APPROVAL'
                ORDER BY id DESC
                """).fetchall()
        return [
            {
                "id": row[0],
                "created_at": row[1],
                "source": row[2],
                "destination": row[3],
                "amount_krw": row[4],
                "status": row[5],
                "reason": row[6],
            }
            for row in rows
        ]

    def mark_status(self, recommendation_id: int, status: str) -> None:
        """Mark a recommendation as approved, rejected or completed."""

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE transfer_recommendations
                SET status = ?, updated_at = ?
                WHERE id = ?
                """,
                (status, datetime.now(UTC).isoformat(), recommendation_id),
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS transfer_recommendations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT,
                    source TEXT NOT NULL,
                    destination TEXT NOT NULL,
                    amount_krw TEXT NOT NULL,
                    status TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """)
