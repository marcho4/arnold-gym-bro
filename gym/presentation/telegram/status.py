"""Visible progress: 👀 on the message right away, «печатает…» while working, 👌 once saved."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

from aiogram import Bot
from aiogram.exceptions import TelegramAPIError
from aiogram.types import Message, ReactionTypeEmoji
from aiogram.utils.chat_action import ChatActionSender

SEEN = "👀"
SAVED = "👌"


async def react(bot: Bot, message: Message, emoji: str | None) -> None:
    """Reactions are a courtesy: a client or chat that refuses them changes nothing."""
    with suppress(TelegramAPIError):
        await bot.set_message_reaction(
            chat_id=message.chat.id,
            message_id=message.message_id,
            reaction=[ReactionTypeEmoji(emoji=emoji)] if emoji else [],
        )


@asynccontextmanager
async def working(bot: Bot, message: Message) -> AsyncIterator[None]:
    await react(bot, message, SEEN)
    async with ChatActionSender.typing(bot=bot, chat_id=message.chat.id):
        yield


async def finish(bot: Bot, message: Message, saved: bool) -> None:
    await react(bot, message, SAVED if saved else None)
