"""Whitelist enforcement before any handler runs."""

import logging
from contextlib import suppress
from typing import Any, Awaitable, Callable

from aiogram import BaseMiddleware
from aiogram.exceptions import TelegramAPIError
from aiogram.types import CallbackQuery, Message, TelegramObject, User

from ..access import Access

log = logging.getLogger(__name__)

Handler = Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]]


class AccessMiddleware(BaseMiddleware):
    """Stops users outside the whitelist. Messages get their ID back; buttons are ignored."""

    DENIED = (
        "Это закрытый бот. Ваш Telegram ID: {id}\n"
        "Отправьте его администратору, чтобы получить доступ."
    )

    def __init__(self, access: Access):
        self.access = access

    async def __call__(self, handler: Handler, event: TelegramObject, data: dict[str, Any]):
        user: User | None = data.get("event_from_user")
        if user is not None and await self.access.is_allowed(user.id):
            return await handler(event, data)
        log.info("access_denied")
        if isinstance(event, Message) and user is not None:
            await event.answer(self.DENIED.format(id=user.id))
        elif isinstance(event, CallbackQuery):
            with suppress(TelegramAPIError):
                await event.answer()
        return None
