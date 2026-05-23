from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Protocol

from loguru import logger

from core.allocation.allocator import SignalRiskBudgetAllocator, VenueSignal
from core.allocation.portfolio_manager import MultiVenuePortfolioManager
from core.strategy.risk_manager import RiskManager
from core.venues.base import OrderResult


class SignalProvider(Protocol):
    """Supplies the latest per-venue signals for an allocation cycle."""

    async def get_signals(self) -> list[VenueSignal]:
        """Return current signals, one per managed venue."""


class AssetManager:
    """Drive allocate -> rebalance cycles across all venues with a global kill switch.

    Each cycle aggregates portfolio equity, records it for drawdown tracking, and
    either de-risks to cash (kill switch active) or computes signal-based target
    weights and rebalances open venues toward them.
    """

    def __init__(
        self,
        manager: MultiVenuePortfolioManager,
        allocator: SignalRiskBudgetAllocator,
        signal_provider: SignalProvider,
        risk: RiskManager | None = None,
    ) -> None:
        self.manager = manager
        self.allocator = allocator
        self.signal_provider = signal_provider
        self.risk = risk

    async def run_once(self, now: datetime | None = None) -> list[OrderResult]:
        """Run a single allocation + rebalance cycle and return submitted orders."""

        state = await self.manager.aggregate()
        open_map = {
            name: venue.broker.is_open(now) for name, venue in self.manager.venues.items()
        }

        if self._kill_switch_active(state.total_equity_base):
            targets = dict.fromkeys(self.manager.venues, 0.0)
            logger.bind(equity=str(state.total_equity_base)).warning("asset_manager_kill_switch")
        else:
            signals = await self.signal_provider.get_signals()
            targets = self.allocator.allocate(signals, open_map)

        return await self.manager.rebalance(targets, now)

    async def run_forever(self, interval_seconds: float = 60.0) -> None:
        """Run allocation cycles on a fixed interval; cycle errors are logged and retried."""

        while True:
            try:
                await self.run_once()
            except Exception as exc:
                if self.risk is not None:
                    self.risk.record_api_error()
                logger.bind(error=str(exc)).exception("asset_manager_cycle_error")
            await asyncio.sleep(interval_seconds)

    def _kill_switch_active(self, total_equity_base) -> bool:
        if self.risk is None:
            return False
        self.risk.record_equity(total_equity_base)
        return self.risk.is_in_kill_switch(total_equity_base)
