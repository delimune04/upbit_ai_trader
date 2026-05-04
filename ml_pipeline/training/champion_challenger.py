from __future__ import annotations

from dataclasses import dataclass

from ml_pipeline.registry.promotion_gate import PromotionGate


@dataclass(frozen=True)
class PromotionDecision:
    """Champion-challenger promotion decision with diagnostic metrics."""

    promote: bool
    metrics: dict[str, float]


class ChampionChallenger:
    """Compare a challenger model against the current champion on OOS data."""

    def __init__(self, gate: PromotionGate) -> None:
        self.gate = gate

    def evaluate(self, champion, challenger) -> PromotionDecision:
        promote, metrics = self.gate.should_promote(champion, challenger)
        return PromotionDecision(promote=promote, metrics=metrics)
