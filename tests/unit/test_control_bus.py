from __future__ import annotations

import pytest

from interfaces.control_bus.command_queue import ControlCommand, InMemoryControlBus


@pytest.mark.asyncio
async def test_in_memory_control_bus_consumes_once() -> None:
    bus = InMemoryControlBus()
    await bus.push_command(ControlCommand.PANIC_SELL, {"reason": "test"})

    first = await bus.consume_pending()
    second = await bus.consume_pending()

    assert first is not None
    assert first.cmd is ControlCommand.PANIC_SELL
    assert first.payload == {"reason": "test"}
    assert second is None


@pytest.mark.asyncio
async def test_pause_flag_persists() -> None:
    bus = InMemoryControlBus()
    await bus.set_paused(True)

    assert await bus.is_paused() is True
