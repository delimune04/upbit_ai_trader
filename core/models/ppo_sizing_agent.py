from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RewardHyperParams:
    """Starting reward coefficients for Phase 2 PPO sizing experiments."""

    lambda_1_cost: float = 1.0
    lambda_2_dd: float = 5.0
    lambda_3_turnover: float = 0.5
    lambda_4_rest: float = 0.05
    drawdown_threshold: float = 0.05
    vol_high_threshold: float = 0.03
    max_daily_turnover: float = 0.5
    fee_rate: float = 0.0005


class PPOSizingReward:
    """Reward function for learning target position percentage, not raw trade action."""

    def __init__(self, params: RewardHyperParams | None = None) -> None:
        self.params = params or RewardHyperParams()

    def compute(
        self,
        step_return: float,
        rolling_vol: float,
        position_delta: float,
        drawdown: float,
        turnover: float,
        target_position: float,
    ) -> float:
        """Compute volatility-normalized reward with cost, DD, turnover and rest terms."""

        p = self.params
        vol_adj_return = step_return / max(rolling_vol, 1e-8)
        cost_penalty = p.lambda_1_cost * abs(position_delta) * p.fee_rate
        dd_excess = max(0.0, drawdown - p.drawdown_threshold)
        dd_penalty = p.lambda_2_dd * dd_excess**2
        turnover_penalty = p.lambda_3_turnover if turnover > p.max_daily_turnover else 0.0
        rest_bonus = (
            p.lambda_4_rest
            if target_position == 0.0 and rolling_vol > p.vol_high_threshold
            else 0.0
        )
        return float(vol_adj_return - cost_penalty - dd_penalty - turnover_penalty + rest_bonus)


class ConservativeSizingAgent:
    """Deterministic placeholder with the same target-position interface as PPO."""

    def __init__(self, max_position_pct: float = 0.30) -> None:
        self.max_position_pct = max_position_pct

    def predict_target_position(self, state: np.ndarray) -> float:
        """Return a bounded target position from Phase 1 state features."""

        if not np.isfinite(state).all() or len(state) < 4:
            return 0.0
        direction, confidence, expected_vol, rule_score = state[:4]
        if direction <= 0 or rule_score <= 0 or confidence < 0.65:
            return 0.0
        raw = direction * confidence * rule_score / max(expected_vol * 20.0, 1.0)
        return float(np.clip(raw, 0.0, self.max_position_pct))
