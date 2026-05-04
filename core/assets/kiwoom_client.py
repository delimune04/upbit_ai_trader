from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal

import aiohttp
from loguru import logger

from core.assets.types import (
    AccountSnapshot,
    AssetClass,
    BrokerName,
    CashBalance,
    Currency,
    Holding,
    Instrument,
    MarketQuote,
    OrderSide,
    OrderTicket,
)
from core.config import KiwoomConfig
from core.execution.upbit_client import AsyncRateLimiter


@dataclass
class KiwoomToken:
    """Kiwoom OAuth token with the raw expiry string returned by the API."""

    token: str
    expires_dt: str


class KiwoomRestClient:
    """Async Kiwoom REST adapter for domestic-stock account, quote and order calls."""

    def __init__(self, config: KiwoomConfig, session: aiohttp.ClientSession | None = None) -> None:
        self.config = config
        self._session = session
        self._owned_session = session is None
        self._token: KiwoomToken | None = None
        self._rate_limiter = AsyncRateLimiter(config.rate_limit_per_second)

    async def __aenter__(self) -> KiwoomRestClient:
        await self._ensure_session()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    async def close(self) -> None:
        """Close the owned HTTP session."""

        if self._session is not None and self._owned_session:
            await self._session.close()
        self._session = None

    async def issue_token(self) -> KiwoomToken:
        """Issue a Kiwoom OAuth token with client credentials."""

        if not self.config.app_key or not self.config.secret_key:
            raise RuntimeError("Kiwoom app key/secret are not configured")
        data = await self._request_json(
            method="POST",
            path="/oauth2/token",
            body={
                "grant_type": "client_credentials",
                "appkey": self.config.app_key,
                "secretkey": self.config.secret_key,
            },
            token_required=False,
        )
        self._token = KiwoomToken(token=str(data["token"]), expires_dt=str(data["expires_dt"]))
        return self._token

    async def request_tr(
        self,
        path: str,
        body: dict[str, object],
        api_id: str,
        cont_yn: str = "N",
        next_key: str = "",
    ) -> dict[str, object]:
        """Call a Kiwoom REST TR endpoint with normalized headers."""

        if self._token is None:
            await self.issue_token()
        headers = {
            "authorization": f"Bearer {self._token.token if self._token else ''}",
            "api-id": api_id,
            "cont-yn": cont_yn,
            "next-key": next_key,
        }
        return await self._request_json("POST", path, body=body, headers=headers)

    async def get_account_snapshot(self) -> AccountSnapshot:
        """Fetch account balances through configured Kiwoom domestic balance TR."""

        if not self.config.enabled:
            return AccountSnapshot(broker=BrokerName.KIWOOM)
        self._require_path(self.config.domestic_balance_path, "KIWOOM_DOMESTIC_BALANCE_PATH")
        data = await self.request_tr(
            path=self.config.domestic_balance_path or "",
            body={"acct_no": self.config.account_no},
            api_id="account_balance",
        )
        return self._parse_account_snapshot(data)

    async def get_quote(self, instrument: Instrument) -> MarketQuote:
        """Fetch a domestic-stock quote through a configured Kiwoom quote TR."""

        self._require_path(self.config.domestic_quote_path, "KIWOOM_DOMESTIC_QUOTE_PATH")
        data = await self.request_tr(
            path=self.config.domestic_quote_path or "",
            body={"stk_cd": instrument.symbol},
            api_id="domestic_quote",
        )
        price = self._extract_decimal(data, ("cur_prc", "price", "stck_prpr", "현재가"))
        return MarketQuote(
            instrument=instrument,
            price=price,
            timestamp=datetime.now(UTC).isoformat(),
        )

    async def submit_order(self, ticket: OrderTicket) -> dict[str, object]:
        """Submit a domestic-stock order through the configured order TR."""

        self._require_path(self.config.domestic_order_path, "KIWOOM_DOMESTIC_ORDER_PATH")
        if ticket.dry_run:
            logger.bind(ticket=ticket).info("kiwoom_dry_run_order")
            return {"dry_run": True, "ticket": ticket}
        body = {
            "acct_no": self.config.account_no,
            "stk_cd": ticket.instrument.symbol,
            "ord_qty": str(ticket.quantity or Decimal("0")),
            "ord_prc": str(ticket.limit_price or Decimal("0")),
            "buy_sell_tp": "2" if ticket.side is OrderSide.BUY else "1",
            "ord_type": ticket.order_type.value,
        }
        return await self.request_tr(
            path=self.config.domestic_order_path or "",
            body=body,
            api_id="domestic_order",
        )

    async def _request_json(
        self,
        method: str,
        path: str,
        body: dict[str, object] | None = None,
        headers: dict[str, str] | None = None,
        token_required: bool = True,
    ) -> dict[str, object]:
        await self._rate_limiter.wait()
        session = await self._ensure_session()
        base = self.config.mock_api_base if self.config.use_mock else self.config.api_base
        timeout = aiohttp.ClientTimeout(total=self.config.request_timeout_seconds)
        request_headers = {"Content-Type": "application/json;charset=UTF-8", **(headers or {})}
        if token_required and self._token is None:
            await self.issue_token()
        async with session.request(
            method,
            f"{base}{path}",
            data=json.dumps(body or {}),
            headers=request_headers,
            timeout=timeout,
        ) as response:
            text = await response.text()
            if response.status >= 400:
                raise RuntimeError(f"Kiwoom API error {response.status}: {text}")
            return json.loads(text)

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    def _parse_account_snapshot(self, data: dict[str, object]) -> AccountSnapshot:
        cash = self._extract_decimal(data, ("cash_krw", "dnca_tot_amt", "예수금"), default="0")
        holdings_raw = data.get("holdings") or data.get("stk_acnt_evlt_prst") or []
        holdings = []
        if isinstance(holdings_raw, list):
            for item in holdings_raw:
                if not isinstance(item, dict):
                    continue
                symbol = str(item.get("symbol") or item.get("stk_cd") or item.get("종목코드") or "")
                if not symbol:
                    continue
                quantity = self._extract_decimal(item, ("quantity", "rmnd_qty", "보유수량"))
                market_price = self._extract_decimal(
                    item, ("price", "cur_prc", "현재가"), default="0"
                )
                avg_price = self._extract_decimal(
                    item, ("avg_price", "avg_prc", "평균단가"), default="0"
                )
                value = quantity * market_price
                holdings.append(
                    Holding(
                        instrument=Instrument(
                            symbol=symbol,
                            name=str(item.get("name") or item.get("stk_nm") or symbol),
                            asset_class=AssetClass.DOMESTIC_STOCK,
                            broker=BrokerName.KIWOOM,
                        ),
                        quantity=quantity,
                        avg_price=avg_price,
                        market_price=market_price,
                        value_krw=value,
                    )
                )
        total = cash + sum((holding.value_krw for holding in holdings), Decimal("0"))
        return AccountSnapshot(
            broker=BrokerName.KIWOOM,
            cash=[CashBalance(BrokerName.KIWOOM, Currency.KRW, cash, cash)],
            holdings=holdings,
            total_equity_krw=total,
            fetched_at=datetime.now(UTC).isoformat(),
        )

    @staticmethod
    def _extract_decimal(
        data: dict[str, object], keys: tuple[str, ...], default: str | None = None
    ) -> Decimal:
        for key in keys:
            value = data.get(key)
            if value not in {None, ""}:
                return Decimal(str(value).replace(",", "").replace("+", ""))
        if default is not None:
            return Decimal(default)
        raise KeyError(f"none of keys found: {keys}")

    @staticmethod
    def _require_path(path: str | None, env_name: str) -> None:
        if not path:
            raise RuntimeError(f"{env_name} must be configured from Kiwoom API Guide before use")


class KiwoomOverseasGatewayClient:
    """Disabled-by-default gateway for overseas stocks until a verified Kiwoom path exists."""

    def __init__(self, config: KiwoomConfig) -> None:
        self.config = config

    async def get_account_snapshot(self) -> AccountSnapshot:
        """Return empty snapshot unless the overseas gateway is explicitly enabled."""

        if not self.config.overseas_enabled:
            return AccountSnapshot(broker=BrokerName.KIWOOM)
        raise RuntimeError(
            "Kiwoom overseas trading requires a verified overseas endpoint or Windows gateway"
        )

    async def get_quote(self, instrument: Instrument) -> MarketQuote:
        raise RuntimeError("Kiwoom overseas quote gateway is not configured")

    async def submit_order(self, ticket: OrderTicket) -> dict[str, object]:
        raise RuntimeError("Kiwoom overseas order gateway is not configured")


async def sleep_for_windows_gateway_notice() -> None:
    """Tiny awaitable used by health checks to keep async callers simple."""

    await asyncio.sleep(0)
