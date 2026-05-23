from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, time
from zoneinfo import ZoneInfo

from core.venues.base import AssetClass


@dataclass(frozen=True)
class Session:
    """A daily trading session in an exchange's local timezone."""

    tz: ZoneInfo
    open_time: time
    close_time: time

    def is_open(self, now_utc: datetime) -> bool:
        """Return whether ``now_utc`` falls in this session on a weekday."""

        local = now_utc.astimezone(self.tz)
        if local.weekday() >= 5:  # Saturday/Sunday
            return False
        return self.open_time <= local.time() < self.close_time


# Regular cash-session hours; holidays are not modeled yet (see is_market_open docstring).
_KRX = Session(ZoneInfo("Asia/Seoul"), time(9, 0), time(15, 30))
_US = Session(ZoneInfo("America/New_York"), time(9, 30), time(16, 0))


def is_market_open(asset_class: AssetClass, now: datetime | None = None) -> bool:
    """Return whether a market is open for regular trading.

    Crypto trades 24/7. Korean (KRX) and US equity sessions follow regular
    cash hours on weekdays in their local timezone. Exchange holidays are not
    yet modeled, so callers should treat this as a necessary—not sufficient—gate
    and still respect venue-side rejections.
    """

    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)

    if asset_class is AssetClass.CRYPTO:
        return True
    if asset_class is AssetClass.KR_STOCK:
        return _KRX.is_open(now)
    if asset_class is AssetClass.US_STOCK:
        return _US.is_open(now)
    return False
