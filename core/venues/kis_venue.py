from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal

import aiohttp
from loguru import logger

from core.venues.base import (
    AccountSnapshot,
    AssetClass,
    Broker,
    OrderRequest,
    OrderResult,
    Quote,
)
from core.venues.calendar import is_market_open
from core.venues.paper_broker import PaperBroker


@dataclass(frozen=True)
class KisConfig:
    """Korea Investment & Securities (KIS) Open API credentials and account."""

    app_key: str
    app_secret: str
    account_no: str  # CANO (8-digit account)
    account_product: str = "01"  # ACNT_PRDT_CD
    base_url: str = "https://openapi.koreainvestment.com:9443"
    request_timeout_seconds: float = 5.0


class KisBroker(Broker):
    """KIS REST adapter with dry-run paper execution.

    Live market data and order endpoints follow the KIS Open API. Until
    ``dry_run`` is disabled (and credentials/network verified), balances and
    fills are simulated by an internal paper book seeded with ``paper_cash``.
    Exchange-specific request details are supplied by subclasses.
    """

    def __init__(
        self,
        config: KisConfig,
        asset_class: AssetClass,
        currency: str,
        name: str,
        fee_rate: Decimal = Decimal("0.0005"),
        dry_run: bool = True,
        paper_cash: Decimal = Decimal("0"),
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        self.config = config
        self.asset_class = asset_class
        self.currency = currency
        self.name = name
        self.fee_rate = fee_rate
        self.dry_run = dry_run
        self._session = session
        self._token: str | None = None
        self._token_expiry: datetime | None = None
        self._paper = (
            PaperBroker(
                name, asset_class, currency, paper_cash, fee_rate, respect_market_hours=False
            )
            if dry_run
            else None
        )

    # --- dry-run helpers -------------------------------------------------
    def set_price(self, symbol: str, price: Decimal) -> None:
        """Seed a mark price for dry-run quotes/fills."""

        if self._paper is None:
            raise RuntimeError("set_price is only available in dry-run mode")
        self._paper.set_price(symbol, price)

    def is_open(self, now: datetime | None = None) -> bool:
        return is_market_open(self.asset_class, now)

    # --- Broker interface ------------------------------------------------
    async def get_quote(self, symbol: str) -> Quote:
        if self._paper is not None:
            return await self._paper.get_quote(symbol)
        price = await self._fetch_price(symbol)
        return Quote(symbol=symbol, price=price, currency=self.currency, asof=datetime.now(UTC))

    async def snapshot(self) -> AccountSnapshot:
        if self._paper is not None:
            return await self._paper.snapshot()
        return await self._fetch_snapshot()

    async def place_order(self, request: OrderRequest, quote: Quote | None = None) -> OrderResult:
        if self._paper is not None:
            quote = quote or await self.get_quote(request.symbol)
            return await self._paper.place_order(request, quote)
        return await self._submit_live_order(request, quote)

    # --- live API (subclass-specific; unverified without credentials) ----
    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def _ensure_token(self) -> str:
        now = datetime.now(UTC)
        if self._token is not None and self._token_expiry and now < self._token_expiry:
            return self._token
        session = await self._ensure_session()
        async with session.post(
            f"{self.config.base_url}/oauth2/tokenP",
            json={
                "grant_type": "client_credentials",
                "appkey": self.config.app_key,
                "appsecret": self.config.app_secret,
            },
            timeout=aiohttp.ClientTimeout(total=self.config.request_timeout_seconds),
        ) as response:
            data = await response.json()
        self._token = data["access_token"]
        logger.bind(venue=self.name).info("kis_token_issued")
        return self._token

    def _auth_headers(self, tr_id: str) -> dict[str, str]:
        return {
            "content-type": "application/json; charset=utf-8",
            "authorization": f"Bearer {self._token}",
            "appkey": self.config.app_key,
            "appsecret": self.config.app_secret,
            "tr_id": tr_id,
        }

    async def _fetch_price(self, symbol: str) -> Decimal:  # pragma: no cover - needs live API
        raise NotImplementedError

    async def _fetch_snapshot(self) -> AccountSnapshot:  # pragma: no cover - needs live API
        raise NotImplementedError

    async def _submit_live_order(
        self, request: OrderRequest, quote: Quote | None
    ) -> OrderResult:  # pragma: no cover - needs live API
        raise NotImplementedError


class KisDomesticBroker(KisBroker):
    """KIS adapter for Korean equities (KRX), priced in KRW."""

    def __init__(self, config: KisConfig, **kwargs: object) -> None:
        super().__init__(
            config,
            asset_class=AssetClass.KR_STOCK,
            currency="KRW",
            name=str(kwargs.pop("name", "kis_kr")),
            **kwargs,  # type: ignore[arg-type]
        )

    async def _fetch_price(self, symbol: str) -> Decimal:  # pragma: no cover - needs live API
        await self._ensure_token()
        session = await self._ensure_session()
        async with session.get(
            f"{self.config.base_url}/uapi/domestic-stock/v1/quotations/inquiry-price",
            headers=self._auth_headers("FHKST01010100"),
            params={"fid_cond_mrkt_div_code": "J", "fid_input_iscd": symbol},
            timeout=aiohttp.ClientTimeout(total=self.config.request_timeout_seconds),
        ) as response:
            data = await response.json()
        return Decimal(str(data["output"]["stck_prpr"]))


class KisOverseasBroker(KisBroker):
    """KIS adapter for overseas (e.g. US) equities, priced in USD."""

    def __init__(self, config: KisConfig, exchange: str = "NAS", **kwargs: object) -> None:
        self.exchange = exchange
        super().__init__(
            config,
            asset_class=AssetClass.US_STOCK,
            currency="USD",
            name=str(kwargs.pop("name", "kis_us")),
            **kwargs,  # type: ignore[arg-type]
        )

    async def _fetch_price(self, symbol: str) -> Decimal:  # pragma: no cover - needs live API
        await self._ensure_token()
        session = await self._ensure_session()
        async with session.get(
            f"{self.config.base_url}/uapi/overseas-price/v1/quotations/price",
            headers=self._auth_headers("HHDFS00000300"),
            params={"AUTH": "", "EXCD": self.exchange, "SYMB": symbol},
            timeout=aiohttp.ClientTimeout(total=self.config.request_timeout_seconds),
        ) as response:
            data = await response.json()
        return Decimal(str(data["output"]["last"]))
