from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger


def configure_logging(log_dir: str | Path = "logs", level: str = "INFO") -> None:
    """Configure structured console and rotating file logging for the process."""

    logger.remove()
    logger.add(
        sys.stderr,
        level=level,
        serialize=False,
        backtrace=False,
        diagnose=False,
        enqueue=True,
    )
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logger.add(
        Path(log_dir) / "trader.jsonl",
        level=level,
        serialize=True,
        rotation="10 MB",
        retention="30 days",
        enqueue=True,
    )
