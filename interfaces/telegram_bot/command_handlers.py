from __future__ import annotations

from datetime import UTC, datetime, timedelta

from interfaces.control_bus.command_queue import ControlBus, ControlCommand
from interfaces.telegram_bot.auth import ChatAuthenticator

try:
    from telegram import Update
    from telegram.ext import Application, CommandHandler, ContextTypes
except ImportError:  # pragma: no cover
    Application = None
    CommandHandler = None
    ContextTypes = None
    Update = object


class TraderTelegramBot:
    """Telegram command adapter for operational trader controls."""

    def __init__(
        self,
        token: str,
        allowed_chat_ids: set[int] | frozenset[int],
        control_bus: ControlBus,
        trader_id: str,
    ) -> None:
        if Application is None:
            raise RuntimeError("python-telegram-bot is required for TraderTelegramBot")
        self.token = token
        self.bus = control_bus
        self.trader_id = trader_id
        self.auth = ChatAuthenticator(allowed_chat_ids)
        self._panic_confirm_until: dict[int, datetime] = {}
        self.app = Application.builder().token(token).build()
        self._register_handlers()

    def _register_handlers(self) -> None:
        self.app.add_handler(CommandHandler("status", self.cmd_status))
        self.app.add_handler(CommandHandler("pause", self.cmd_pause))
        self.app.add_handler(CommandHandler("resume", self.cmd_resume))
        self.app.add_handler(CommandHandler("panic_sell", self.cmd_panic_sell))
        self.app.add_handler(CommandHandler("confirm_panic", self.cmd_confirm_panic))
        self.app.add_handler(CommandHandler("threshold", self.cmd_threshold))
        self.app.add_handler(CommandHandler("recent", self.cmd_recent))

    async def run_polling(self) -> None:
        """Run the Telegram bot polling loop."""

        await self.app.initialize()
        await self.app.start()
        await self.app.updater.start_polling()

    async def cmd_status(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Return a compact operational status."""

        if not await self._authorized(update):
            return
        await update.message.reply_text(self._stamp("status OK; dashboard has portfolio details"))

    async def cmd_pause(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Pause trading through the persistent control flag."""

        if not await self._authorized(update):
            return
        await self.bus.set_paused(True)
        await update.message.reply_text(self._stamp("trading paused"))

    async def cmd_resume(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Resume trading through the persistent control flag."""

        if not await self._authorized(update):
            return
        await self.bus.set_paused(False)
        await update.message.reply_text(self._stamp("trading resumed"))

    async def cmd_panic_sell(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Ask for a second confirmation before sending PANIC_SELL."""

        if not await self._authorized(update):
            return
        chat_id = update.effective_chat.id
        self._panic_confirm_until[chat_id] = datetime.now(UTC) + timedelta(seconds=30)
        await update.message.reply_text(self._stamp("reply /confirm_panic within 30s"))

    async def cmd_confirm_panic(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Push PANIC_SELL when a valid confirmation window exists."""

        if not await self._authorized(update):
            return
        chat_id = update.effective_chat.id
        if self._panic_confirm_until.get(chat_id, datetime.min.replace(tzinfo=UTC)) < datetime.now(
            UTC
        ):
            await update.message.reply_text(self._stamp("panic confirmation expired"))
            return
        await self.bus.push_command(ControlCommand.PANIC_SELL)
        await update.message.reply_text(self._stamp("PANIC_SELL sent"))

    async def cmd_threshold(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Validate and persist a confidence threshold override."""

        if not await self._authorized(update):
            return
        if not context.args:
            await update.message.reply_text(self._stamp("usage: /threshold 0.65"))
            return
        value = float(context.args[0])
        if not 0.5 <= value <= 0.95:
            await update.message.reply_text(self._stamp("threshold must be 0.5-0.95"))
            return
        await self.bus.set_confidence_threshold(value)
        await self.bus.push_command(ControlCommand.SET_CONFIDENCE_THRESHOLD, {"value": value})
        await update.message.reply_text(self._stamp(f"threshold set to {value:.2f}"))

    async def cmd_recent(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Placeholder for recent trade audit summaries."""

        if not await self._authorized(update):
            return
        await update.message.reply_text(self._stamp("recent trade audit is available in SQLite"))

    async def _authorized(self, update: Update) -> bool:
        chat = update.effective_chat
        if chat is None:
            return False
        return self.auth.allowed(chat.id)

    def _stamp(self, message: str) -> str:
        return f"[{datetime.now(UTC).isoformat()}][{self.trader_id}] {message}"
