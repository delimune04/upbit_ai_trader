from __future__ import annotations

from datetime import UTC, datetime

from core.venues.base import AssetClass
from core.venues.calendar import is_market_open

# 2026-05-25 is a Monday; 2026-05-23 is a Saturday.
_MON = lambda h, m=0: datetime(2026, 5, 25, h, m, tzinfo=UTC)  # noqa: E731
_SAT = lambda h, m=0: datetime(2026, 5, 23, h, m, tzinfo=UTC)  # noqa: E731


def test_crypto_is_always_open() -> None:
    assert is_market_open(AssetClass.CRYPTO, _SAT(3)) is True
    assert is_market_open(AssetClass.CRYPTO, _MON(19)) is True


def test_krx_open_during_local_session_only() -> None:
    # 10:00 KST == 01:00 UTC (open); 16:00 KST == 07:00 UTC (after close).
    assert is_market_open(AssetClass.KR_STOCK, _MON(1)) is True
    assert is_market_open(AssetClass.KR_STOCK, _MON(7)) is False


def test_us_open_during_local_session_only() -> None:
    # 10:00 EDT == 14:00 UTC (open); 01:00 UTC is the prior evening ET (closed).
    assert is_market_open(AssetClass.US_STOCK, _MON(14)) is True
    assert is_market_open(AssetClass.US_STOCK, _MON(1)) is False


def test_equities_closed_on_weekends() -> None:
    assert is_market_open(AssetClass.KR_STOCK, _SAT(1)) is False
    assert is_market_open(AssetClass.US_STOCK, _SAT(14)) is False
