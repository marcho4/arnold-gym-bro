import logging

import httpx
from aiogram import Bot
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from .application.access import AccessService
from .application.chat import ChatService
from .application.coach import CoachService
from .application.journal import JournalService
from .application.program import ProgramService
from .application.share import ShareService
from .config import Settings, database_url
from .infrastructure.db.uow import SqlUnitOfWorkFactory
from .infrastructure.llm.client import ChatCompletions
from .infrastructure.llm.coach import LlmCoach
from .infrastructure.llm.hype import HYPE_TIMEOUT, LlmHypeWriter
from .infrastructure.llm.interpreter import LlmInterpreter
from .infrastructure.llm.jev import JevClassifier, SystemOne
from .infrastructure.llm.program import PROGRAM_TIMEOUT, LlmProgramWriter
from .infrastructure.speech import HttpSpeechToText
from .presentation.telegram import build_dispatcher
from .presentation.telegram.menu import publish_commands

log = logging.getLogger(__name__)
ALLOWED_UPDATES = ["message", "callback_query"]


async def run(settings: Settings, bot_class: type[Bot] = Bot) -> None:
    if not settings.telegram_token or not settings.llm_api_key:
        raise SystemExit("Заполните TELEGRAM_BOT_TOKEN и LLM_API_KEY в .env.")

    engine = create_async_engine(database_url(), pool_pre_ping=True)
    try:
        async with httpx.AsyncClient() as http, bot_class(settings.telegram_token) as bot:
            uow = SqlUnitOfWorkFactory(async_sessionmaker(engine, expire_on_commit=False))
            completions = ChatCompletions(
                http, settings.llm_base_url, settings.llm_api_key, settings.llm_model
            )
            classifier = JevClassifier(
                SystemOne(http, settings.llm_base_url, settings.llm_api_key, settings.jev_model)
            )
            chat = ChatService(
                uow,
                LlmInterpreter(completions),
                JournalService(),
                CoachService(uow, LlmCoach(completions), settings.timezone),
                classifier,
            )
            programs = ProgramService(uow, LlmProgramWriter(
                ChatCompletions(
                    http, settings.llm_base_url, settings.llm_api_key, settings.program_model,
                    timeout=PROGRAM_TIMEOUT,
                ),
                effort=settings.program_reasoning_effort,
            ))
            await programs.recover()
            shares = ShareService(uow, LlmHypeWriter(ChatCompletions(
                http, settings.llm_base_url, settings.llm_api_key, settings.llm_model,
                timeout=HYPE_TIMEOUT,
            )))
            speech = HttpSpeechToText(
                http, settings.stt_base_url, settings.stt_api_key, settings.stt_model
            )
            dp = build_dispatcher(
                chat=chat,
                access=AccessService(uow, settings.admin_ids),
                programs=programs,
                shares=shares,
                speech=speech,
                zone=settings.timezone,
            )

            @dp.shutdown()
            async def _shutdown() -> None:
                await dp["program_handlers"].shutdown()

            await publish_commands(bot, settings.admin_ids)
            # Sequential handling confirms an update to Telegram only after it was handled.
            # With tasks, a restart during a slow model call would lose the message: aiogram
            # does not wait for running handlers when polling stops.
            await dp.start_polling(
                bot,
                handle_as_tasks=False,
                close_bot_session=False,
                allowed_updates=ALLOWED_UPDATES,
            )
    finally:
        await engine.dispose()
