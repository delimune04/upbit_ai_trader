from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from core.assets.types import AccountSnapshot, AssetClass, AssetSignal, Instrument, TargetWeight
from core.config import AllocationConfig


@dataclass(frozen=True)
class AllocationPlan:
    """Target portfolio weights and rationale for a rebalance cycle."""

    targets: list[TargetWeight]
    cash_weight: Decimal
    reason: str

    def weight_for(self, instrument: Instrument) -> Decimal:
        """Return the target weight for an instrument, or zero when absent."""

        for target in self.targets:
            if target.instrument == instrument:
                return target.weight
        return Decimal("0")


class StableScoreAllocator:
    """Conservative multi-asset allocator optimized for slower, steadier decisions."""

    def __init__(self, config: AllocationConfig) -> None:
        self.config = config

    def allocate(
        self,
        snapshots: list[AccountSnapshot],
        signals: list[AssetSignal],
    ) -> AllocationPlan:
        """Build bounded target weights from confidence-filtered risk-adjusted signals."""

        total_equity = sum((snapshot.total_equity_krw for snapshot in snapshots), Decimal("0"))
        if total_equity <= 0:
            return AllocationPlan([], Decimal("1"), "no_equity")

        eligible = [
            signal
            for signal in signals
            if signal.confidence >= self.config.min_signal_confidence
            and signal.score > 0
            and signal.expected_vol > 0
        ]
        if not eligible:
            return AllocationPlan([], Decimal("1"), "no_eligible_signal")

        raw_scores = {
            signal.instrument: Decimal(
                str(max(signal.score, 0.0) * signal.confidence / max(signal.expected_vol, 1e-6))
            )
            for signal in eligible
        }
        score_sum = sum(raw_scores.values(), Decimal("0"))
        if score_sum <= 0:
            return AllocationPlan([], Decimal("1"), "zero_score")

        investable = max(Decimal("0"), Decimal("1") - self.config.min_cash_pct)
        bucket_caps = {
            AssetClass.CRYPTO: self.config.max_crypto_pct,
            AssetClass.DOMESTIC_STOCK: self.config.max_domestic_stock_pct,
            AssetClass.OVERSEAS_STOCK: self.config.max_overseas_stock_pct,
        }
        bucket_used = {asset_class: Decimal("0") for asset_class in bucket_caps}
        targets: list[TargetWeight] = []

        for instrument, score in sorted(raw_scores.items(), key=lambda item: item[1], reverse=True):
            desired = investable * score / score_sum
            capped = min(
                desired,
                self.config.max_single_asset_pct,
                max(
                    Decimal("0"),
                    bucket_caps[instrument.asset_class] - bucket_used[instrument.asset_class],
                ),
            )
            if capped <= 0:
                continue
            bucket_used[instrument.asset_class] += capped
            targets.append(
                TargetWeight(
                    instrument=instrument,
                    weight=capped.quantize(Decimal("0.0001")),
                    reason="risk_adjusted_signal_cap",
                )
            )

        total_target = sum((target.weight for target in targets), Decimal("0"))
        cash_weight = max(Decimal("0"), Decimal("1") - total_target)
        return AllocationPlan(
            targets=targets,
            cash_weight=cash_weight.quantize(Decimal("0.0001")),
            reason="stable_score_allocation",
        )


def default_watchlist() -> list[Instrument]:
    """Return a conservative starter universe for crypto and liquid Korean stocks."""

    from core.assets.types import BrokerName, Currency

    return [
        Instrument("KRW-BTC", "Bitcoin", AssetClass.CRYPTO, BrokerName.UPBIT, Currency.KRW),
        Instrument("KRW-ETH", "Ethereum", AssetClass.CRYPTO, BrokerName.UPBIT, Currency.KRW),
        Instrument("005930", "Samsung Electronics", AssetClass.DOMESTIC_STOCK, BrokerName.KIWOOM),
        Instrument("000660", "SK hynix", AssetClass.DOMESTIC_STOCK, BrokerName.KIWOOM),
        Instrument("069500", "KODEX 200", AssetClass.DOMESTIC_STOCK, BrokerName.KIWOOM),
        Instrument("360750", "TIGER US S&P500", AssetClass.DOMESTIC_STOCK, BrokerName.KIWOOM),
    ]


def neutral_signal(instrument: Instrument, reason: str = "neutral") -> AssetSignal:
    """Return a conservative placeholder signal that keeps the allocator in cash."""

    return AssetSignal(
        instrument=instrument,
        score=0.0,
        confidence=0.0,
        expected_return=0.0,
        expected_vol=1.0,
        reason=reason,
    )
