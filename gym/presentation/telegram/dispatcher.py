"""Assembles routers, filters and middlewares into one dispatcher."""

from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from aiogram import Dispatcher, Router

from ...application.access import AccessService
from ...application.chat import ChatService
from ...application.ports import SpeechToText
from .filters import PrivateChat
from .handlers import AdminHandlers, ChatHandlers, Clock, on_error
from .messenger import Messenger
from .middlewares import AccessMiddleware, UserLock
from .voice import VoiceReader


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def build_dispatcher(
    *,
    chat: ChatService,
    access: AccessService,
    speech: SpeechToText,
    zone: ZoneInfo,
    clock: Clock = utc_now,
) -> Dispatcher:
    """Private chats only, whitelist first, admin commands before the journal catch-all."""
    dp = Dispatcher(disable_fsm=True)
    dp.update.outer_middleware(UserLock())
    dp.errors.register(on_error)
    root = Router(name="private")
    root.message.filter(PrivateChat())
    root.callback_query.filter(PrivateChat())
    root.message.middleware(AccessMiddleware(access))
    root.callback_query.middleware(AccessMiddleware(access))
    AdminHandlers(access).register(root)
    ChatHandlers(chat, VoiceReader(speech), Messenger(chat), zone, clock).register(root)
    dp.include_router(root)
    return dp
