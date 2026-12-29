import logging

import httpx
from aiogram import Bot
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from .application import dispatch as _dispatch
from .application.access import AccessService
from .application.chat import ChatService
from .application.coach import CoachService
from .application.heatmap import HeatmapService
from .application.journal import JournalService
from .application.program import ProgramService
from .application.share import ShareService
from .config import LOCAL_STT_URL, ModelSpec, Settings, database_url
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
from .presentation.telegram.tracing import TelegramCallTracing

log = logging.getLogger(__name__)
ALLOWED_UPDATES = ["message", "callback_query"]
INTERPRETER_INTENTS = (
    _dispatch.JOURNAL_INTENTS
    | _dispatch.FALLBACK_INTENTS
    | getattr(_dispatch, "PROFILE_INTENTS", frozenset())
)
COACH_INTENTS = _dispatch.COACH_INTENTS


def _format_spec(spec: ModelSpec) -> str:
    return f"{spec.model}@{spec.reasoning_effort}" if spec.reasoning_effort else spec.model


async def run(settings: Settings, bot_class: type[Bot] = Bot) -> None:
    if not settings.telegram_token or not settings.llm_api_key:
        raise SystemExit("Заполните TELEGRAM_BOT_TOKEN и LLM_API_KEY в .env.")

    engine = create_async_engine(database_url(), pool_pre_ping=True)
    limits = httpx.Limits(
        max_connections=20,
        max_keepalive_connections=10,
        keepalive_expiry=settings.http_keepalive_expiry,
    )
    try:
        async with httpx.AsyncClient(limits=limits) as http, bot_class(
            settings.telegram_token
        ) as bot:
            bot.session.middleware(TelegramCallTracing())
            uow = SqlUnitOfWorkFactory(async_sessionmaker(engine, expire_on_commit=False))

            clients: dict[ModelSpec, ChatCompletions] = {}

            def client_for(spec: ModelSpec) -> ChatCompletions:
                client = clients.get(spec)
                if client is None:
                    client = ChatCompletions(
                        http,
                        settings.llm_base_url,
                        settings.llm_api_key,
                        spec.model,
                        reasoning_effort=spec.reasoning_effort,
                    )
                    clients[spec] = client
                return client

            interpreter_spec = settings.interpreter_spec()
            fast_interpreter_spec = settings.fast_interpreter_spec()
            coach_spec = settings.coach_spec()
            fast_coach_spec = settings.fast_coach_spec()
            intent_specs = settings.intent_model_map()

            journal_overrides = {
                intent: client_for(spec)
                for intent, spec in intent_specs.items()
                if intent in INTERPRETER_INTENTS
            }
            coach_overrides = {
                intent: client_for(spec)
                for intent, spec in intent_specs.items()
                if intent in COACH_INTENTS
            }

            classifier = JevClassifier(
                SystemOne(http, settings.llm_base_url, settings.llm_api_key, settings.jev_model)
            )
            interpreter = LlmInterpreter(
                client_for(interpreter_spec),
                fast_completions=client_for(fast_interpreter_spec),
                intent_completions=journal_overrides,
            )
            coach = LlmCoach(
                client_for(coach_spec),
                fast_completions=client_for(fast_coach_spec),
                intent_completions=coach_overrides,
            )
            coach_service = CoachService(uow, coach, settings.timezone)
            chat = ChatService(
                uow,
                interpreter,
                JournalService(),
                coach_service,
                classifier,
                fast_path=settings.fast_path_enabled,
                speculative_journal=settings.speculative_journal,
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
                http,
                settings.llm_base_url,
                settings.llm_api_key,
                fast_coach_spec.model,
                timeout=HYPE_TIMEOUT,
                reasoning_effort=fast_coach_spec.reasoning_effort,
            )))
            log.info(
                "bot_configured jev=%s interp=%s fast_interp=%s coach=%s fast_coach=%s "
                "program=%s intent_overrides=%d stream=%s fast_path=%s speculative=%s concurrent=%s",
                settings.jev_model,
                _format_spec(interpreter_spec),
                _format_spec(fast_interpreter_spec),
                _format_spec(coach_spec),
                _format_spec(fast_coach_spec),
                _format_spec(ModelSpec(settings.program_model, settings.program_reasoning_effort)),
                len(intent_specs),
                settings.stream_coach,
                settings.fast_path_enabled,
                settings.speculative_journal,
                settings.concurrent_updates,
            )
            speech = HttpSpeechToText(
                http, settings.stt_base_url, settings.stt_api_key, settings.stt_model,
                send_trace=settings.stt_base_url == LOCAL_STT_URL,
            )
            dp = build_dispatcher(
                chat=chat,
                access=AccessService(uow, settings.admin_ids),
                programs=programs,
                shares=shares,
                heatmaps=HeatmapService(uow),
                speech=speech,
                zone=settings.timezone,
                stream_coach=settings.stream_coach,
            )

            @dp.shutdown()
            async def _shutdown() -> None:
                await dp["program_handlers"].shutdown()

            await publish_commands(bot, settings.admin_ids)
            # Sequential handling (default: CONCURRENT_UPDATES=false) confirms an update to
            # Telegram only after it was handled. With tasks (CONCURRENT_UPDATES=true), a
            # restart during a slow model call would lose the message: aiogram does not wait
            # for running handlers when polling stops.
            await dp.start_polling(
                bot,
                handle_as_tasks=settings.concurrent_updates,
                close_bot_session=False,
                allowed_updates=ALLOWED_UPDATES,
            )
    finally:
        await engine.dispose()
