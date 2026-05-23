from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RewardHyperParams:
    """Reward shaping weights for the PPO position-sizing agent.

    The reward trades realized return against risk and trading costs so the
    agent learns to size positions, not to over-trade.
    """

    return_weight: float = 1.0
    drawdown_penalty: float = 2.0
    turnover_penalty: float = 0.1
    volatility_penalty: float = 0.5
    holding_penalty: float = 0.0


def compute_reward(
    realized_return: float,
    drawdown: float,
    turnover: float,
    volatility: float,
    holding_fraction: float,
    params: RewardHyperParams | None = None,
) -> float:
    """Combine return and risk/cost penalties into a single scalar reward."""

    params = params or RewardHyperParams()
    return (
        params.return_weight * realized_return
        - params.drawdown_penalty * abs(drawdown)
        - params.turnover_penalty * abs(turnover)
        - params.volatility_penalty * abs(volatility)
        - params.holding_penalty * abs(holding_fraction)
    )
