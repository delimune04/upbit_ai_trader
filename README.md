# Upbit AI Trader

Production-oriented scaffold for a self-adaptive Upbit + Kiwoom multi-asset trading system.

This repository implements the first safe slice of the architecture:

- rule-based Phase 0 baseline
- Phase 1 hybrid decision engine with ML abstention and rule confirmation
- multi-asset allocation across Upbit crypto and Kiwoom domestic stocks
- Kiwoom REST adapter with explicit TR path configuration
- risk manager with drawdown kill switch
- async Upbit client and order manager in dry-run-first mode
- Redis control bus for Telegram/dashboard commands
- cash transfer recommendation queue with manual approval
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
python -m core.multi_asset_main
streamlit run interfaces/streamlit_dashboard/app.py
python -m interfaces.telegram_bot.command_handlers
```

For local Windows use, double-click:

```text
scripts/run_dashboard.bat
```

## Kiwoom Notes

Kiwoom REST API requires a Kiwoom account, API service application, allowed IP
registration, App Key and App Secret. Configure Kiwoom TR endpoint paths from
the official API Guide in `.env` before live use.

Kiwoom OpenAPI+ is OCX/ActiveX based and therefore Windows GUI oriented. The
Linux/AWS path should use Kiwoom REST where available; overseas-stock trading is
kept behind a disabled gateway until a verified Kiwoom endpoint or Windows
gateway is configured.

## Cash Movement

The program can recommend moving cash between Upbit and Kiwoom when venue scores
diverge, but it does not automatically initiate bank, securities, or exchange
transfers. Recommendations are written to `transfer_recommendations` for manual
review in the dashboard.

## Phased Rollout

1. Run Phase 0.5 in dry-run or tiny capital mode using rules, risk checks, and
   the control bus.
2. Collect live prediction/decision logs for at least one week.
3. Train a challenger model and promote only through the statistical gate.
4. Enable the Transformer as an AND-gated enhancer, not as a standalone trader.
5. Add PPO sizing only after Phase 1 is stable out-of-sample.
