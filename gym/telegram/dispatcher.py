"""Composition of routers into a dispatcher."""

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from aiogram import Dispatcher, Router

from ..access import Access
from .filters import PrivateChat
from .handlers import AdminHandlers, ButtonHandlers, ErrorHandlers, JournalHandlers
from .middlewares import AccessMiddleware
from .protocols import Clock, Dialog, Transcriber
from .replies import ResultSender
from .voice import VoiceTranscriber


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def build_dispatcher(
    dialog: Dialog,
    speech: Transcriber,
    zone: ZoneInfo,
    access: Access,
    clock: Clock = utc_now,
) -> Dispatcher:
    """Private chats only; whitelist first; admin commands before the journal catch-all."""
    sender = ResultSender()
    root = Router(name="private")
    root.message.filter(PrivateChat())
    root.callback_query.filter(PrivateChat())
    root.message.middleware(AccessMiddleware(access))
    root.callback_query.middleware(AccessMiddleware(access))
    root.include_routers(
        AdminHandlers(access).router,
        JournalHandlers(dialog, VoiceTranscriber(speech), sender, zone).router,
        ButtonHandlers(dialog, sender, zone, clock).router,
    )
    dp = Dispatcher(disable_fsm=True)
    dp.include_routers(ErrorHandlers().router, root)
    return dp
