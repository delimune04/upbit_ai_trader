from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from core.config import RiskConfig


@dataclass
class RiskState:
    """Mutable risk state derived from live equity and API-health observations."""

    peak_equity: Decimal = Decimal("0")
    day_start_equity: Decimal = Decimal("0")
    last_day: str = ""
    api_error_times: deque[datetime] = field(default_factory=deque)
    manual_kill_switch: bool = False


class RiskManager:
    """Centralized safety checks and capital caps for order decisions."""

    def __init__(self, config: RiskConfig, state: RiskState | None = None) -> None:
        self.config = config
        self.state = state or RiskState()

    def record_equity(self, equity: Decimal, now: datetime | None = None) -> None:
        """Update peak and daily equity anchors used by drawdown checks."""

        now = now or datetime.now(UTC)
        today = now.date().isoformat()
        if self.state.last_day != today:
            self.state.last_day = today
            self.state.day_start_equity = equity
        if self.state.peak_equity <= 0:
            self.state.peak_equity = equity
        else:
            self.state.peak_equity = max(self.state.peak_equity, equity)

    def record_api_error(self, now: datetime | None = None) -> None:
        """Record an API error timestamp for automatic pause thresholds."""

        now = now or datetime.now(UTC)
        self.state.api_error_times.append(now)
        cutoff = now - timedelta(minutes=1)
        while self.state.api_error_times and self.state.api_error_times[0] < cutoff:
            self.state.api_error_times.popleft()

    def api_error_rate_exceeded(self) -> bool:
        """Return whether one-minute API errors exceed the configured threshold."""

        return len(self.state.api_error_times) > self.config.max_api_errors_per_minute

    def total_drawdown(self, equity: Decimal) -> Decimal:
        """Return drawdown from peak as a positive fraction."""

        if self.state.peak_equity <= 0:
            return Decimal("0")
        return max(Decimal("0"), (self.state.peak_equity - equity) / self.state.peak_equity)

    def daily_drawdown(self, equity: Decimal) -> Decimal:
        """Return drawdown from day-start equity as a positive fraction."""

        if self.state.day_start_equity <= 0:
            return Decimal("0")
        return max(
            Decimal("0"), (self.state.day_start_equity - equity) / self.state.day_start_equity
        )

    def is_in_kill_switch(self, equity: Decimal | None = None) -> bool:
        """Return whether trading should be halted by manual or drawdown controls."""

        if self.state.manual_kill_switch or self.api_error_rate_exceeded():
            return True
        if equity is None:
            return False
        return (
            self.daily_drawdown(equity) >= self.config.max_daily_drawdown
            or self.total_drawdown(equity) >= self.config.max_total_drawdown
        )

    def set_manual_kill_switch(self, enabled: bool) -> None:
        """Enable or disable a manual kill switch."""

        self.state.manual_kill_switch = enabled

    def cap_position_size(
        self,
        requested_pct: float,
        cash_krw: Decimal | None = None,
        equity_krw: Decimal | None = None,
    ) -> float:
        """Cap a requested position fraction by risk config and available cash."""

        requested = Decimal(str(max(requested_pct, 0.0)))
        capped = min(requested, self.config.max_position_pct)
        if cash_krw is not None and equity_krw is not None and equity_krw > 0:
            cash_cap = max(Decimal("0"), cash_krw / equity_krw)
            capped = min(capped, cash_cap)
        return float(capped)

    def validate_order_notional(self, notional_krw: Decimal) -> bool:
        """Return whether an order notional is above the Upbit minimum."""

        return notional_krw >= self.config.min_order_krw
