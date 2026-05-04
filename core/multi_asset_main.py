from __future__ import annotations

import asyncio

from core.assets.allocation import StableScoreAllocator
from core.assets.cash_transfer import CashTransferPlanner, CashTransferQueue
from core.assets.kiwoom_client import KiwoomRestClient
from core.assets.manager import MultiAssetManager, MultiAssetStateStore
from core.assets.rebalancer import PortfolioRebalancer
from core.assets.types import BrokerName
from core.assets.upbit_adapter import UpbitBrokerAdapter
from core.config import load_config
from core.execution.upbit_client import UpbitClient
from core.logging import configure_logging


async def amain() -> None:
    """Run the multi-asset portfolio manager."""

    configure_logging()
    config = load_config()
    brokers = {}

    upbit_client = UpbitClient(config.upbit)
    brokers[BrokerName.UPBIT] = UpbitBrokerAdapter(
        upbit_client,
        markets=config.upbit.markets,
        dry_run=config.dry_run,
    )
    if config.kiwoom.enabled:
        brokers[BrokerName.KIWOOM] = KiwoomRestClient(config.kiwoom)

    manager = MultiAssetManager(
        brokers=brokers,
        allocator=StableScoreAllocator(config.allocation),
        rebalancer=PortfolioRebalancer(config.allocation, dry_run=config.dry_run),
        transfer_planner=CashTransferPlanner(config.allocation),
        transfer_queue=CashTransferQueue(config.database_path),
        state_store=MultiAssetStateStore(config.database_path),
    )
    await manager.run_forever(config.allocation.rebalance_interval_seconds)


if __name__ == "__main__":
    asyncio.run(amain())
