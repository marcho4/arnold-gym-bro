"""Process lifecycle: settings, connections and long polling."""

import logging

import httpx
from aiogram import Bot
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from ..access import Access
from ..ai import AI
from ..config import Settings, database_url
from ..dialog import DialogService
from ..trainer import FitnessAI, TrainerService
from .dispatcher import build_dispatcher

log = logging.getLogger(__name__)


class BotApplication:
    ALLOWED_UPDATES = ["message", "callback_query"]

    def __init__(self, settings: Settings):
        if not settings.telegram_token or not settings.llm_api_key:
            raise SystemExit("Заполните TELEGRAM_BOT_TOKEN и LLM_API_KEY в .env.")
        if not settings.admin_ids:
            # The bot still answers with the sender's ID so the owner can find theirs.
            log.warning("ADMIN_IDS is empty: every user is denied")
        self.settings = settings

    async def run(self) -> None:
        engine = create_async_engine(database_url(), pool_pre_ping=True)
        try:
            async with httpx.AsyncClient() as client, Bot(self.settings.telegram_token) as bot:
                sessions = async_sessionmaker(engine, expire_on_commit=False)
                speech = AI(client, self.settings)
                journal = DialogService(sessions, speech.parse)
                dialog = TrainerService(journal, FitnessAI(client, self.settings))
                access = Access(sessions, self.settings.admin_ids)
                dp = build_dispatcher(dialog, speech, self.settings.timezone, access)
                await dp.start_polling(
                    bot,
                    handle_as_tasks=False,
                    close_bot_session=False,
                    allowed_updates=self.ALLOWED_UPDATES,
                )
        finally:
            await engine.dispose()
