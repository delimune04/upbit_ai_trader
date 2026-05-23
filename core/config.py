from __future__ import annotations

import os
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from dotenv import load_dotenv


def _decimal_env(name: str, default: str) -> Decimal:
    return Decimal(os.getenv(name, default))


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


@dataclass(frozen=True)
class UpbitConfig:
    """Credentials and endpoint settings for Upbit API calls."""

    access_key: str
    secret_key: str
    market: str = "KRW-BTC"
    api_base: str = "https://api.upbit.com"
    websocket_url: str = "wss://api.upbit.com/websocket/v1"
    request_timeout_seconds: float = 5.0
    rate_limit_per_second: int = 8


@dataclass(frozen=True)
class RiskConfig:
    """Numeric risk limits used by the live trading loop."""

    max_position_pct: Decimal = Decimal("0.30")
    max_daily_drawdown: Decimal = Decimal("0.05")
    max_total_drawdown: Decimal = Decimal("0.10")
    min_order_krw: Decimal = Decimal("5000")
    fee_rate: Decimal = Decimal("0.0005")
    max_api_errors_per_minute: int = 10


@dataclass(frozen=True)
class ModelConfig:
    """Production model discovery and inference settings."""

    model_path: str | None
    registry_dir: Path
    confidence_threshold: float = 0.65
    feature_count: int = 32
    sequence_length: int = 120
    horizon_minutes: int = 15


@dataclass(frozen=True)
class AppConfig:
    """Top-level app configuration loaded once at process startup."""

    trader_id: str
    environment: str
    dry_run: bool
    redis_url: str
    database_path: Path
    upbit: UpbitConfig
    risk: RiskConfig
    model: ModelConfig
    telegram_bot_token: str | None
    telegram_allowed_chat_ids: frozenset[int]


def load_config(env_file: str | Path | None = ".env") -> AppConfig:
    """Load environment-backed configuration without exposing secrets in code."""

    if env_file:
        load_dotenv(env_file)

    allowed_chat_ids = frozenset(
        int(item.strip())
        for item in os.getenv("TELEGRAM_ALLOWED_CHAT_IDS", "").split(",")
        if item.strip()
    )

    return AppConfig(
        trader_id=os.getenv("TRADER_ID", "upbit-ai-trader-dev"),
        environment=os.getenv("ENVIRONMENT", "development"),
        dry_run=_bool_env("DRY_RUN", True),
        redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        database_path=Path(os.getenv("DATABASE_PATH", "data/trader.sqlite3")),
        upbit=UpbitConfig(
            access_key=os.getenv("UPBIT_ACCESS_KEY", ""),
            secret_key=os.getenv("UPBIT_SECRET_KEY", ""),
            market=os.getenv("UPBIT_MARKET", "KRW-BTC"),
            api_base=os.getenv("UPBIT_API_BASE", "https://api.upbit.com"),
            websocket_url=os.getenv("UPBIT_WS_URL", "wss://api.upbit.com/websocket/v1"),
        ),
        risk=RiskConfig(
            max_position_pct=_decimal_env("MAX_POSITION_PCT", "0.30"),
            max_daily_drawdown=_decimal_env("MAX_DAILY_DRAWDOWN", "0.05"),
            max_total_drawdown=_decimal_env("MAX_TOTAL_DRAWDOWN", "0.10"),
            min_order_krw=_decimal_env("MIN_ORDER_KRW", "5000"),
            fee_rate=_decimal_env("FEE_RATE", "0.0005"),
            max_api_errors_per_minute=int(os.getenv("MAX_API_ERRORS_PER_MINUTE", "10")),
        ),
        model=ModelConfig(
            model_path=os.getenv("MODEL_PATH") or None,
            registry_dir=Path(os.getenv("MODEL_REGISTRY_DIR", "models/registry")),
            confidence_threshold=float(os.getenv("CONFIDENCE_THRESHOLD", "0.65")),
        ),
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN") or None,
        telegram_allowed_chat_ids=allowed_chat_ids,
    )
