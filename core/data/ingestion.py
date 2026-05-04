from __future__ import annotations

from loguru import logger

from core.data.feature_store import FeatureStore
from core.execution.upbit_client import UpbitClient


class UpbitIngestionService:
    """Continuously stream public ticks into the feature store."""

    def __init__(self, client: UpbitClient, feature_store: FeatureStore) -> None:
        self.client = client
        self.feature_store = feature_store

    async def run_forever(self) -> None:
        """Subscribe to ticks and update features until cancelled."""

        async for tick in self.client.subscribe_ticks():
            await self.feature_store.update_tick(tick)
            logger.bind(market=tick.market, price=str(tick.trade_price)).debug("tick_ingested")
