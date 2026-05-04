from __future__ import annotations

from collections import defaultdict, deque
from datetime import UTC, datetime, timedelta


class ChatAuthenticator:
    """Whitelist and rate-limit Telegram chat IDs."""

    def __init__(
        self, allowed_chat_ids: set[int] | frozenset[int], max_commands_per_minute: int = 30
    ) -> None:
        self.allowed_chat_ids = frozenset(allowed_chat_ids)
        self.max_commands_per_minute = max_commands_per_minute
        self._commands: dict[int, deque[datetime]] = defaultdict(deque)

    def allowed(self, chat_id: int, now: datetime | None = None) -> bool:
        """Return True when the chat ID is whitelisted and below the rate limit."""

        if chat_id not in self.allowed_chat_ids:
            return False
        now = now or datetime.now(UTC)
        bucket = self._commands[chat_id]
        cutoff = now - timedelta(minutes=1)
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_commands_per_minute:
            return False
        bucket.append(now)
        return True
