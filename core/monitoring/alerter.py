from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import aiohttp
from loguru import logger


@dataclass(frozen=True)
class TelegramAlertConfig:
    """Telegram alert destination."""

    bot_token: str
    chat_id: int
    trader_id: str


class TelegramAlerter:
    """Small async Telegram push-notification adapter."""

    def __init__(self, config: TelegramAlertConfig) -> None:
        self.config = config

    async def send_alert(self, message: str) -> None:
        """Send a timestamped alert message."""

        text = f"[{datetime.now(UTC).isoformat()}][{self.config.trader_id}] {message}"
        url = f"https://api.telegram.org/bot{self.config.bot_token}/sendMessage"
        try:
            async with (
                aiohttp.ClientSession() as session,
                session.post(
                    url, json={"chat_id": self.config.chat_id, "text": text}, timeout=5
                ) as response,
            ):
                if response.status >= 400:
                    logger.bind(status=response.status).warning("telegram_alert_failed")
        except Exception as exc:
            logger.bind(error=str(exc)).warning("telegram_alert_error")


class NoopAlerter:
    """Alert adapter for local dry-runs and tests."""

    async def send_alert(self, message: str) -> None:
        logger.bind(message=message).info("alert_noop")
