from __future__ import annotations

from decimal import Decimal


class FxConverter:
    """Convert amounts between currencies into a single base currency.

    Rates are stored as base-units-per-foreign-unit (e.g. KRW base with
    ``{"USD": 1350}`` means 1 USD = 1350 KRW). The base currency maps to 1.
    """

    def __init__(self, base_currency: str, rates: dict[str, Decimal] | None = None) -> None:
        self.base_currency = base_currency
        self._rates: dict[str, Decimal] = {base_currency: Decimal("1")}
        if rates:
            for currency, rate in rates.items():
                self.set_rate(currency, rate)

    def set_rate(self, currency: str, rate: Decimal) -> None:
        """Set how many base-currency units one unit of ``currency`` is worth."""

        if rate <= 0:
            raise ValueError("fx rate must be positive")
        self._rates[currency] = Decimal(str(rate))

    def to_base(self, amount: Decimal, currency: str) -> Decimal:
        """Convert ``amount`` in ``currency`` into the base currency."""

        return amount * self._require(currency)

    def from_base(self, amount: Decimal, currency: str) -> Decimal:
        """Convert a base-currency ``amount`` into ``currency``."""

        return amount / self._require(currency)

    def _require(self, currency: str) -> Decimal:
        rate = self._rates.get(currency)
        if rate is None:
            raise KeyError(f"no fx rate for {currency} -> {self.base_currency}")
        return rate
