from __future__ import annotations

from dataclasses import dataclass, field

from core.venues.base import AssetClass


@dataclass(frozen=True)
class VenueSignal:
    """Per-venue directional view used to set target allocation weights.

    ``direction`` is in [-1, 1], ``confidence`` in [0, 1]. ``expected_return``
    and ``expected_vol`` are over the model horizon and drive risk scaling.
    """

    venue: str
    asset_class: AssetClass
    symbol: str
    direction: float
    confidence: float
    expected_return: float = 0.0
    expected_vol: float = 1.0


@dataclass(frozen=True)
class AllocationConfig:
    """Risk-budget limits for the signal-based allocator."""

    max_gross_exposure: float = 0.90
    per_class_cap: dict[AssetClass, float] = field(
        default_factory=lambda: {
            AssetClass.CRYPTO: 0.40,
            AssetClass.KR_STOCK: 0.50,
            AssetClass.US_STOCK: 0.50,
        }
    )
    per_venue_cap: float = 0.35
    min_vol: float = 1e-3


class SignalRiskBudgetAllocator:
    """Turn per-venue signals into long-only target weights of total equity.

    Each open venue gets a raw score of ``max(direction, 0) * confidence``
    scaled by inverse volatility (a risk-budget tilt toward higher-conviction,
    lower-risk venues). Scores are normalized to the gross-exposure budget, then
    clipped by per-venue and per-asset-class caps. Closed markets get weight 0.
    """

    def __init__(self, config: AllocationConfig | None = None) -> None:
        self.config = config or AllocationConfig()

    def allocate(
        self,
        signals: list[VenueSignal],
        open_map: dict[str, bool] | None = None,
    ) -> dict[str, float]:
        """Return ``{venue: target_weight}`` summing to <= max_gross_exposure."""

        open_map = open_map or {}
        raw: dict[str, float] = {}
        for signal in signals:
            if not open_map.get(signal.venue, True):
                raw[signal.venue] = 0.0
                continue
            edge = max(signal.direction, 0.0) * max(min(signal.confidence, 1.0), 0.0)
            vol = max(abs(signal.expected_vol), self.config.min_vol)
            raw[signal.venue] = edge / vol

        total = sum(raw.values())
        if total <= 0:
            return dict.fromkeys(raw, 0.0)

        scale = min(self.config.max_gross_exposure, total) / total
        class_by_venue = {s.venue: s.asset_class for s in signals}
        class_used: dict[AssetClass, float] = {}
        weights: dict[str, float] = {}
        for venue, score in raw.items():
            weight = min(score * scale, self.config.per_venue_cap)
            asset_class = class_by_venue.get(venue)
            if asset_class is not None:
                cap = self.config.per_class_cap.get(asset_class, self.config.max_gross_exposure)
                headroom = max(0.0, cap - class_used.get(asset_class, 0.0))
                weight = min(weight, headroom)
                class_used[asset_class] = class_used.get(asset_class, 0.0) + weight
            weights[venue] = weight
        return weights
