# Upbit AI Trader

Production-oriented scaffold for a self-adaptive Upbit crypto trading system.

This repository implements the first safe slice of the architecture:

- rule-based Phase 0 baseline
- Phase 1 hybrid decision engine with ML abstention and rule confirmation
- risk manager with drawdown kill switch
- async Upbit client and order manager in dry-run-first mode
- Redis control bus for Telegram/dashboard commands
- Transformer inference/training scaffolding and promotion gates
- pytest coverage for the safety-critical strategy paths

## Safety Defaults

Live trading is disabled by default. Set `DRY_RUN=false` only after configuring
API keys, Redis, SQLite storage, alerting, and a tested strategy configuration.

Never commit `.env` or API keys. Use `.env.example` as the template.

## Local Setup

```powershell
py -m venv .venv
.\.venv\Scripts\python -m pip install -U pip
.\.venv\Scripts\python -m pip install -e ".[dev]"
.\.venv\Scripts\pytest
```

Optional ML dependencies are separated because PyTorch/MLflow are large:

```powershell
.\.venv\Scripts\python -m pip install -e ".[ml]"
```

## Main Entrypoints

```powershell
python -m core.main
streamlit run interfaces/streamlit_dashboard/app.py
python -m interfaces.telegram_bot.command_handlers
```

## Multi-Venue Asset Management

Beyond single-market Upbit trading, `core/venues` and `core/allocation` manage
capital across crypto and equities under one base currency (KRW):

- `core/venues`: a `Broker` interface with adapters for Upbit crypto
  (`UpbitBroker`) and Korea Investment & Securities equities — domestic/KRW
  (`KisDomesticBroker`) and overseas/US-USD (`KisOverseasBroker`). A
  `PaperBroker` simulates fills for dry-run and tests, and a trading calendar
  gates equity orders to weekday cash sessions (crypto trades 24/7).
- `core/allocation`: `SignalRiskBudgetAllocator` turns per-venue signals into
  long-only target weights (risk-budget tilt, per-class/venue caps);
  `MultiVenuePortfolioManager` values every venue in the base currency via
  `FxConverter` and rebalances open venues toward target with a drift band;
  `AssetManager` runs allocate -> rebalance cycles with a portfolio-wide kill
  switch.

Execution is dry-run-first: adapters use live market data but simulate fills
through an internal paper book until `dry_run=False` and credentials are set.

```python
from decimal import Decimal

from core.allocation.allocator import SignalRiskBudgetAllocator
from core.allocation.fx import FxConverter
from core.allocation.portfolio_manager import MultiVenuePortfolioManager, Venue
from core.venues.base import AssetClass
from core.venues.paper_broker import PaperBroker

crypto = PaperBroker("upbit", AssetClass.CRYPTO, "KRW", Decimal("1000000"))
crypto.set_price("KRW-BTC", Decimal("50000000"))
us = PaperBroker("kis_us", AssetClass.US_STOCK, "USD", Decimal("1000"))
us.set_price("AAPL", Decimal("200"))

manager = MultiVenuePortfolioManager(
    [Venue(crypto, "KRW-BTC"), Venue(us, "AAPL")],
    FxConverter("KRW", {"USD": Decimal("1300")}),
)
allocator = SignalRiskBudgetAllocator()
```

## Phased Rollout

1. Run Phase 0.5 in dry-run or tiny capital mode using rules, risk checks, and
   the control bus.
2. Collect live prediction/decision logs for at least one week.
3. Train a challenger model and promote only through the statistical gate.
4. Enable the Transformer as an AND-gated enhancer, not as a standalone trader.
5. Add PPO sizing only after Phase 1 is stable out-of-sample.
