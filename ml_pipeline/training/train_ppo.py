from __future__ import annotations

from core.models.ppo_sizing_agent import RewardHyperParams


def default_reward_hyperparams() -> RewardHyperParams:
    """Return the recommended starting PPO reward hyperparameters."""

    return RewardHyperParams()
