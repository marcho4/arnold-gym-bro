import asyncio
import logging
from contextlib import suppress
from typing import Any, Awaitable, Callable
from weakref import WeakValueDictionary

from aiogram import BaseMiddleware
from aiogram.exceptions import TelegramAPIError
from aiogram.types import CallbackQuery, Message, TelegramObject, User

from ...application.access import AccessService
from ...application.tracing import span

log = logging.getLogger(__name__)
Handler = Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]]


class UserLock(BaseMiddleware):
    """Updates of one user run one at a time and in arrival order.

    Polling is sequential today; this keeps the guarantee if updates are ever fed
    concurrently (tasks, webhooks). As an outer update middleware it takes the lock
    before any I/O, so updates acquire it in the order they arrived.
    """

    def __init__(self) -> None:
        self.locks: WeakValueDictionary[int, asyncio.Lock] = WeakValueDictionary()

    async def __call__(self, handler: Handler, event: TelegramObject, data: dict[str, Any]):
        user: User | None = data.get("event_from_user")
        if user is None:
            return await handler(event, data)
        lock = self.locks.get(user.id)
        if lock is None:
            lock = asyncio.Lock()
            self.locks[user.id] = lock
        with span("user_lock"):
            await lock.acquire()
        try:
            return await handler(event, data)
        finally:
            lock.release()


class AccessMiddleware(BaseMiddleware):
    """Stops users outside the whitelist. Messages get their ID back; buttons are ignored."""

    DENIED = (
        "Это закрытый бот. Ваш Telegram ID: {id}\n"
        "Отправьте его администратору, чтобы получить доступ."
    )

    def __init__(self, access: AccessService):
        self.access = access

    async def __call__(self, handler: Handler, event: TelegramObject, data: dict[str, Any]):
        user: User | None = data.get("event_from_user")
        with span("access"):
            allowed = user is not None and await self.access.is_allowed(user.id)
        if allowed:
            return await handler(event, data)
        log.info("access_denied")
        if isinstance(event, Message) and user is not None:
            await event.answer(self.DENIED.format(id=user.id))
        elif isinstance(event, CallbackQuery):
            with suppress(TelegramAPIError):
                await event.answer()
        return None
