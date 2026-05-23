from __future__ import annotations

from decimal import Decimal

import pytest

from core.allocation.fx import FxConverter


def test_to_and_from_base_roundtrip() -> None:
    fx = FxConverter("KRW", {"USD": Decimal("1300")})

    assert fx.to_base(Decimal("10"), "USD") == Decimal("13000")
    assert fx.to_base(Decimal("5000"), "KRW") == Decimal("5000")
    assert fx.from_base(Decimal("13000"), "USD") == Decimal("10")


def test_unknown_currency_raises() -> None:
    fx = FxConverter("KRW")

    with pytest.raises(KeyError):
        fx.to_base(Decimal("1"), "JPY")


def test_non_positive_rate_rejected() -> None:
    fx = FxConverter("KRW")

    with pytest.raises(ValueError):
        fx.set_rate("USD", Decimal("0"))
