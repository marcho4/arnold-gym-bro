"""Hooks that tie aiogram into tracing: one trace per update, one span per API call."""

import time
from typing import Any

from aiogram import Bot, Dispatcher
from aiogram.client.session.middlewares.base import (
    BaseRequestMiddleware,
    NextRequestMiddlewareType,
)
from aiogram.methods import Response, TelegramMethod
from aiogram.methods.base import TelegramType
from aiogram.types import Update

from ...application.tracing import span, start_trace


def _kind(update: Update) -> str:
    if update.callback_query is not None:
        return "button"
    message = update.message
    if message is None:
        return "other"
    if message.voice is not None:
        return "voice"
    if message.text is None:
        return "other"
    return "command" if message.text.startswith("/") else "text"


class TracedDispatcher(Dispatcher):
    """The trace wraps ``feed_update`` rather than a middleware, to cover error handlers too."""

    async def feed_update(self, bot: Bot, update: Update, **kwargs: Any) -> Any:
        with start_trace("update", update_id=update.update_id, kind=_kind(update)) as root:
            if update.message is not None:
                # Waiting in Telegram and behind earlier updates. Telegram rounds to a second.
                age = time.time() - update.message.date.timestamp()
                root.set(age_ms=max(0, round(age * 1000)))
            return await super().feed_update(bot, update, **kwargs)


class TelegramCallTracing(BaseRequestMiddleware):
    async def __call__(
        self,
        make_request: NextRequestMiddlewareType[TelegramType],
        bot: Bot,
        method: TelegramMethod[TelegramType],
    ) -> Response[TelegramType]:
        with span(f"tg.{method.__api_method__}"):
            return await make_request(bot, method)
