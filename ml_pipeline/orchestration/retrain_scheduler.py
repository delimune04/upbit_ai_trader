from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrainSchedule:
    """Default weekly retraining schedule in KST."""

    day_of_week: str = "sun"
    hour: int = 2
    minute: int = 0
    timezone: str = "Asia/Seoul"
