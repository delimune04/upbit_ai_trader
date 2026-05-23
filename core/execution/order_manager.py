from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal

from loguru import logger

from core.execution.portfolio import Fill, Portfolio
from core.execution.upbit_client import OrderRequest, UpbitClient
from core.strategy.decision_engine import Action, TradeSignal
from core.strategy.risk_manager import RiskManager


@dataclass(frozen=True)
class ExecutionResult:
    """Order execution result used by metrics and alerts."""

    submitted: bool
    dry_run: bool
    reason: str
    exchange_response: dict[str, object] | None = None


class OrderManager:
    """Convert strategy signals into Upbit orders with dry-run and risk gates."""

    def __init__(
        self,
        client: UpbitClient,
        portfolio: Portfolio,
        risk_manager: RiskManager,
        dry_run: bool = True,
    ) -> None:
        self.client = client
        self.portfolio = portfolio
        self.risk = risk_manager
        self.dry_run = dry_run

    async def execute(self, signal: TradeSignal, last_price_krw: Decimal) -> ExecutionResult:
        """Execute a LONG/EXIT signal or return a no-op result for HOLD."""

        if signal.action == Action.HOLD:
            return ExecutionResult(False, self.dry_run, signal.reason)
        if signal.action == Action.LONG:
            return await self._enter_long(signal, last_price_krw)
        if signal.action == Action.EXIT:
            return await self._exit_position(signal, last_price_krw)
        return ExecutionResult(False, self.dry_run, f"unsupported_action:{signal.action.name}")

    async def _enter_long(self, signal: TradeSignal, last_price_krw: Decimal) -> ExecutionResult:
        notional = self.portfolio.equity_krw * Decimal(str(signal.size_pct))
        # Reserve the taker fee so gross + fee never exceeds available cash.
        affordable = self.portfolio.cash_krw / (Decimal("1") + self.risk.config.fee_rate)
        notional = min(notional, affordable)
        if not self.risk.validate_order_notional(notional):
            return ExecutionResult(False, self.dry_run, "below_min_order")

        if self.dry_run:
            logger.bind(notional=str(notional), reason=signal.reason).info("dry_run_bid")
            quantity = notional / last_price_krw
            fee = notional * self.risk.config.fee_rate
            await self.portfolio.record_fill(
                Fill(
                    market=self.portfolio.market,
                    side="bid",
                    price_krw=last_price_krw,
                    quantity=quantity,
                    fee_krw=fee,
                    reason=signal.reason,
                    created_at=datetime.now(UTC),
                )
            )
            return ExecutionResult(True, True, signal.reason)

        response = await self.client.create_order(
            OrderRequest(
                market=self.portfolio.market,
                side="bid",
                ord_type="price",
                price=notional,
            )
        )
        return ExecutionResult(True, False, signal.reason, response)

    async def _exit_position(self, signal: TradeSignal, last_price_krw: Decimal) -> ExecutionResult:
        position = self.portfolio.position
        if position is None:
            return ExecutionResult(False, self.dry_run, "no_position")
        quantity = position.quantity * Decimal(str(min(signal.size_pct, 1.0)))
        if quantity <= 0:
            return ExecutionResult(False, self.dry_run, "zero_quantity")

        if self.dry_run:
            logger.bind(quantity=str(quantity), reason=signal.reason).info("dry_run_ask")
            fee = last_price_krw * quantity * self.risk.config.fee_rate
            await self.portfolio.record_fill(
                Fill(
                    market=self.portfolio.market,
                    side="ask",
                    price_krw=last_price_krw,
                    quantity=quantity,
                    fee_krw=fee,
                    reason=signal.reason,
                    created_at=datetime.now(UTC),
                )
            )
            return ExecutionResult(True, True, signal.reason)

        response = await self.client.create_order(
            OrderRequest(
                market=self.portfolio.market,
                side="ask",
                ord_type="market",
                volume=quantity,
            )
        )
        return ExecutionResult(True, False, signal.reason, response)
