from __future__ import annotations

import asyncio
from decimal import Decimal

from loguru import logger

from core.config import AppConfig, load_config
from core.data.feature_store import FeatureStore
from core.execution.order_manager import OrderManager
from core.execution.portfolio import Portfolio
from core.execution.upbit_client import UpbitClient
from core.logging import configure_logging
from core.models.base_model import Prediction, StaticPredictionModel
from core.models.transformer_predictor import TransformerInferenceWrapper
from core.monitoring.alerter import NoopAlerter
from core.monitoring.metrics_emitter import MetricsEmitter
from core.strategy.decision_engine import Action, HybridDecisionEngine, SqliteDecisionAuditSink
from core.strategy.risk_manager import RiskManager
from core.strategy.technical_filters import TechnicalRuleEngine
from interfaces.control_bus.command_queue import ControlBus, ControlCommand
from ml_pipeline.registry.model_registry import ModelRegistry


class TraderApp:
    """Phase 0/1 real-time trader loop with control-bus and hot-reload hooks."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.bus = ControlBus(config.redis_url)
        self.client = UpbitClient(config.upbit)
        self.feature_store = FeatureStore(
            config.redis_url,
            sequence_length=config.model.sequence_length,
            feature_count=config.model.feature_count,
        )
        self.portfolio = Portfolio.load_or_create(config.database_path, config.upbit.market)
        self.risk = RiskManager(config.risk)
        self.registry = ModelRegistry(config.model.registry_dir)
        self.ml_model = self._load_model_or_rules_only()
        self.rules = TechnicalRuleEngine()
        self.audit = SqliteDecisionAuditSink(config.database_path)
        self.engine = HybridDecisionEngine(
            self.ml_model,
            self.rules,
            self.risk,
            confidence_threshold=config.model.confidence_threshold,
            audit_sink=self.audit,
        )
        self.order_manager = OrderManager(
            self.client,
            self.portfolio,
            self.risk,
            dry_run=config.dry_run,
        )
        self.metrics = MetricsEmitter()
        self.alerter = NoopAlerter()

    async def run_forever(self) -> None:
        """Run the trader loop forever; loop errors alert and recover on next tick."""

        async with self.client:
            async for tick in self.client.subscribe_ticks():
                try:
                    await self._handle_pending_command()
                    if await self.bus.is_paused():
                        continue
                    self._maybe_reload_model()

                    await self.feature_store.update_tick(tick)
                    features = self.feature_store.window_array()
                    ohlcv = self.feature_store.ohlcv_df()

                    self.risk.record_equity(self.portfolio.equity_krw)
                    signal = self.engine.decide(features, ohlcv, self.portfolio)
                    result = await self.order_manager.execute(signal, tick.trade_price)
                    self.metrics.emit_decision(
                        signal,
                        self.portfolio.equity_krw,
                        self.portfolio.position_pct,
                    )
                    logger.bind(
                        action=signal.action.name,
                        reason=signal.reason,
                        dry_run=result.dry_run,
                    ).info("trader_cycle")
                except Exception as exc:
                    self.risk.record_api_error()
                    logger.exception("trader_loop_error")
                    await self.alerter.send_alert(f"loop error: {exc}")

    async def _handle_pending_command(self) -> None:
        cmd = await self.bus.consume_pending()
        if cmd is None:
            return
        if cmd.cmd == ControlCommand.PAUSE:
            await self.bus.set_paused(True)
        elif cmd.cmd == ControlCommand.RESUME:
            await self.bus.set_paused(False)
        elif cmd.cmd == ControlCommand.PANIC_SELL:
            if self.portfolio.has_position():
                ticker = await self.client.get_ticker(self.config.upbit.market)
                price = Decimal(str(ticker["trade_price"]))
                await self.order_manager.execute(
                    signal=self._panic_signal(),
                    last_price_krw=price,
                )
            await self.bus.set_paused(True)
        elif cmd.cmd == ControlCommand.SET_CONFIDENCE_THRESHOLD:
            value = float(cmd.payload.get("value", self.engine.conf_th))
            self.engine.conf_th = value

    def _panic_signal(self):
        from core.strategy.decision_engine import TradeSignal

        return TradeSignal(Action.EXIT, 1.0, "panic_sell", {"manual": True})

    def _maybe_reload_model(self) -> None:
        if self.registry.has_new_version(self.ml_model.version):
            model_path = self.registry.latest_production_path()
            if model_path is not None:
                self.ml_model = TransformerInferenceWrapper(
                    model_path=model_path,
                    sequence_length=self.config.model.sequence_length,
                    feature_count=self.config.model.feature_count,
                    horizon_minutes=self.config.model.horizon_minutes,
                )
                self.ml_model.warmup()
                self.engine.ml = self.ml_model

    def _load_model_or_rules_only(self):
        model_path = self.config.model.model_path or self.registry.latest_production_path()
        if model_path:
            model = TransformerInferenceWrapper(
                model_path=model_path,
                sequence_length=self.config.model.sequence_length,
                feature_count=self.config.model.feature_count,
                horizon_minutes=self.config.model.horizon_minutes,
            )
            model.warmup()
            return model
        return StaticPredictionModel(
            Prediction(
                direction=0.0,
                confidence=0.0,
                expected_return=0.0,
                expected_vol=1.0,
                horizon_minutes=self.config.model.horizon_minutes,
                model_version="rules-only",
            ),
            healthy=False,
        )


async def amain() -> None:
    """Load config and run the trader."""

    configure_logging()
    app = TraderApp(load_config())
    await app.run_forever()


if __name__ == "__main__":
    asyncio.run(amain())
