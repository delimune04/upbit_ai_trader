from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from decimal import Decimal
from urllib.parse import urlencode

import aiohttp
import jwt
from loguru import logger

from core.config import UpbitConfig
from core.data.feature_store import Tick, tick_from_upbit_payload


@dataclass(frozen=True)
class OrderRequest:
    """Upbit order request normalized for the order manager."""

    market: str
    side: str
    ord_type: str
    price: Decimal | None = None
    volume: Decimal | None = None


class AsyncRateLimiter:
    """Simple process-local async rate limiter."""

    def __init__(self, rate_per_second: int) -> None:
        self.interval = 1.0 / max(rate_per_second, 1)
        self._lock = asyncio.Lock()
        self._last_call = 0.0

    async def wait(self) -> None:
        """Wait until the next request slot is available."""

        async with self._lock:
            loop = asyncio.get_running_loop()
            now = loop.time()
            delay = self.interval - (now - self._last_call)
            if delay > 0:
                await asyncio.sleep(delay)
            self._last_call = loop.time()


class UpbitClient:
    """Async Upbit REST and WebSocket client with timeout and rate limiting."""

    def __init__(self, config: UpbitConfig, session: aiohttp.ClientSession | None = None) -> None:
        self.config = config
        self._session = session
        self._owned_session = session is None
        self._rate_limiter = AsyncRateLimiter(config.rate_limit_per_second)

    async def __aenter__(self) -> UpbitClient:
        await self._ensure_session()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    async def close(self) -> None:
        """Close the owned HTTP session."""

        if self._session is not None and self._owned_session:
            await self._session.close()
        self._session = None

    async def get_balances(self) -> list[dict[str, object]]:
        """Fetch account balances from the authenticated Upbit REST API."""

        return await self._request_json("GET", "/v1/accounts")

    async def get_ticker(self, market: str | None = None) -> dict[str, object]:
        """Fetch the latest ticker for one market."""

        data = await self._request_json(
            "GET",
            "/v1/ticker",
            params={"markets": market or self.config.market},
            auth=False,
        )
        return data[0]

    async def create_order(self, request: OrderRequest) -> dict[str, object]:
        """Place an authenticated order. Callers should keep dry-run checks outside this method."""

        params: dict[str, str] = {
            "market": request.market,
            "side": request.side,
            "ord_type": request.ord_type,
        }
        if request.price is not None:
            params["price"] = self._decimal_str(request.price)
        if request.volume is not None:
            params["volume"] = self._decimal_str(request.volume)
        return await self._request_json("POST", "/v1/orders", params=params)

    async def subscribe_ticks(self, market: str | None = None) -> AsyncIterator[Tick]:
        """Yield public trade ticks from the Upbit WebSocket feed."""

        session = await self._ensure_session()
        subscribe_market = market or self.config.market
        payload = [
            {"ticket": str(uuid.uuid4())},
            {"type": "trade", "codes": [subscribe_market], "is_only_realtime": True},
        ]
        while True:
            try:
                async with session.ws_connect(
                    self.config.websocket_url,
                    heartbeat=30,
                    timeout=self.config.request_timeout_seconds,
                ) as ws:
                    await ws.send_json(payload)
                    async for msg in ws:
                        if msg.type == aiohttp.WSMsgType.BINARY:
                            yield tick_from_upbit_payload(json.loads(msg.data.decode("utf-8")))
                        elif msg.type == aiohttp.WSMsgType.TEXT:
                            yield tick_from_upbit_payload(json.loads(msg.data))
                        elif msg.type in {aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR}:
                            break
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.bind(error=str(exc)).warning("upbit_websocket_reconnect")
                await asyncio.sleep(2.0)

    async def _request_json(
        self,
        method: str,
        path: str,
        params: dict[str, str] | None = None,
        auth: bool = True,
    ) -> object:
        await self._rate_limiter.wait()
        session = await self._ensure_session()
        url = f"{self.config.api_base}{path}"
        headers = self._auth_headers(params or {}) if auth else {}
        timeout = aiohttp.ClientTimeout(total=self.config.request_timeout_seconds)

        async with session.request(
            method,
            url,
            params=params if method == "GET" else None,
            json=params if method != "GET" else None,
            headers=headers,
            timeout=timeout,
        ) as response:
            text = await response.text()
            if response.status >= 400:
                raise RuntimeError(f"Upbit API error {response.status}: {text}")
            return json.loads(text)

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    def _auth_headers(self, params: dict[str, str]) -> dict[str, str]:
        if not self.config.access_key or not self.config.secret_key:
            raise RuntimeError("Upbit credentials are not configured")
        payload = {
            "access_key": self.config.access_key,
            "nonce": str(uuid.uuid4()),
        }
        if params:
            query = urlencode(params).encode()
            payload["query_hash"] = hashlib.sha512(query).hexdigest()
            payload["query_hash_alg"] = "SHA512"
        token = jwt.encode(payload, self.config.secret_key, algorithm="HS256")
        return {"Authorization": f"Bearer {token}"}

    @staticmethod
    def _decimal_str(value: Decimal) -> str:
        return format(value.normalize(), "f")
