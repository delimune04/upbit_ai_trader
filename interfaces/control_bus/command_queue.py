from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum

try:
    import redis.asyncio as redis_async
except ImportError:  # pragma: no cover
    redis_async = None


class ControlCommand(Enum):
    """Commands accepted by the trader loop."""

    PAUSE = "pause"
    RESUME = "resume"
    PANIC_SELL = "panic_sell"
    SET_MAX_POSITION = "set_max_position"
    SWITCH_STRATEGY = "switch_strategy"
    SET_CONFIDENCE_THRESHOLD = "set_confidence_threshold"


@dataclass(frozen=True)
class CommandEnvelope:
    """Serialized command payload stored in Redis."""

    cmd: ControlCommand
    payload: dict[str, object]


class ControlBus:
    """Redis-backed asynchronous command queue and persistent pause flag."""

    def __init__(self, redis_url: str, namespace: str = "trader:control") -> None:
        if redis_async is None:
            raise RuntimeError("redis package is required for ControlBus")
        self.r = redis_async.from_url(redis_url, decode_responses=True)
        self.ns = namespace

    async def push_command(
        self, cmd: ControlCommand, payload: dict[str, object] | None = None
    ) -> None:
        """Push a one-shot command consumed by the trader loop."""

        await self.r.set(
            f"{self.ns}:pending",
            json.dumps({"cmd": cmd.value, "payload": payload or {}}),
            ex=300,
        )
        await self.r.publish("trader:events", "new_command")

    async def consume_pending(self) -> CommandEnvelope | None:
        """Consume and delete the current pending command, if present."""

        key = f"{self.ns}:pending"
        raw = await self.r.get(key)
        if raw is None:
            return None
        await self.r.delete(key)
        data = json.loads(raw)
        return CommandEnvelope(cmd=ControlCommand(data["cmd"]), payload=data.get("payload", {}))

    async def is_paused(self) -> bool:
        """Return the persistent paused state."""

        return await self.r.get(f"{self.ns}:paused") == "1"

    async def set_paused(self, val: bool) -> None:
        """Set the persistent paused state."""

        await self.r.set(f"{self.ns}:paused", "1" if val else "0")

    async def set_confidence_threshold(self, value: float) -> None:
        """Persist a manually adjusted confidence threshold."""

        await self.r.set(f"{self.ns}:confidence_threshold", str(value))

    async def get_confidence_threshold(self) -> float | None:
        """Return a manually adjusted confidence threshold when present."""

        raw = await self.r.get(f"{self.ns}:confidence_threshold")
        return float(raw) if raw is not None else None


class InMemoryControlBus:
    """Test-friendly control bus with the same async surface as Redis ControlBus."""

    def __init__(self) -> None:
        self.pending: CommandEnvelope | None = None
        self.paused = False
        self.confidence_threshold: float | None = None

    async def push_command(
        self, cmd: ControlCommand, payload: dict[str, object] | None = None
    ) -> None:
        self.pending = CommandEnvelope(cmd=cmd, payload=payload or {})

    async def consume_pending(self) -> CommandEnvelope | None:
        current = self.pending
        self.pending = None
        return current

    async def is_paused(self) -> bool:
        return self.paused

    async def set_paused(self, val: bool) -> None:
        self.paused = val

    async def set_confidence_threshold(self, value: float) -> None:
        self.confidence_threshold = value

    async def get_confidence_threshold(self) -> float | None:
        return self.confidence_threshold
