from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from aiogram import Dispatcher, Router

from ...application.access import AccessService
from ...application.chat import ChatService
from ...application.heatmap import HeatmapService
from ...application.ports import SpeechToText
from ...application.program import ProgramService
from ...application.share import ShareService
from .filters import PrivateChat
from .handlers import AdminHandlers, ChatHandlers, Clock, on_error
from .heatmap import HeatmapHandlers
from .messenger import Messenger
from .middlewares import AccessMiddleware, UserLock
from .program import ProgramHandlers
from .share import ShareHandlers
from .tracing import TracedDispatcher
from .voice import VoiceReader


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def build_dispatcher(
    *,
    chat: ChatService,
    access: AccessService,
    programs: ProgramService,
    shares: ShareService,
    heatmaps: HeatmapService,
    speech: SpeechToText,
    zone: ZoneInfo,
    clock: Clock = utc_now,
    stream_coach: bool = True,
) -> Dispatcher:
    """Private chats only, whitelist first, admin commands before the journal catch-all."""
    dp = TracedDispatcher(disable_fsm=True)
    dp.update.outer_middleware(UserLock())
    dp.errors.register(on_error)
    root = Router(name="private")
    root.message.filter(PrivateChat())
    root.callback_query.filter(PrivateChat())
    root.message.middleware(AccessMiddleware(access))
    root.callback_query.middleware(AccessMiddleware(access))
    AdminHandlers(access).register(root)
    messenger = Messenger(chat)
    program = ProgramHandlers(programs, access, messenger, zone, clock)
    program.register(root)  # before the journal's catch-all command and button handlers
    ShareHandlers(shares, zone, clock).register(root)
    HeatmapHandlers(heatmaps, zone, clock).register(root)
    ChatHandlers(
        chat, VoiceReader(speech), messenger, zone, clock, stream_coach=stream_coach
    ).register(root)
    dp["program_handlers"] = program
    dp.include_router(root)
    return dp
