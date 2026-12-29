import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, nullcontext, suppress

from aiogram import Bot
from aiogram.exceptions import TelegramAPIError
from aiogram.types import Message, ReactionTypeEmoji
from aiogram.utils.chat_action import ChatActionSender

from ...application.tracing import span

SEEN = "👀"
SAVED = "👌"


class WorkStatus:
    """Tracks the background 'seen' reaction so later reactions never race ahead of it."""

    def __init__(self, seen: asyncio.Task[None]):
        self._seen = seen

    async def wait_seen(self) -> None:
        with suppress(Exception), span("status.wait_seen"):
            await self._seen


async def react(bot: Bot, message: Message, emoji: str | None) -> None:
    """Reactions are a courtesy: a client or chat that refuses them changes nothing."""
    with suppress(TelegramAPIError):
        await bot.set_message_reaction(
            chat_id=message.chat.id,
            message_id=message.message_id,
            reaction=[ReactionTypeEmoji(emoji=emoji)] if emoji else [],
        )


@asynccontextmanager
async def working(
    bot: Bot, message: Message, *, typing: bool = True
) -> AsyncGenerator[WorkStatus, None]:
    """👀 while the body runs, plus "typing" for turns that may wait for a model.

    Menu commands and buttons pass no typing: Telegram keeps it on screen for about five
    seconds after the last call, long after an instant answer is ready.
    """
    seen = asyncio.create_task(react(bot, message, SEEN))
    state = WorkStatus(seen)
    try:
        action = (
            ChatActionSender.typing(bot=bot, chat_id=message.chat.id) if typing else nullcontext()
        )
        async with action:
            await asyncio.sleep(0)
            yield state
    except asyncio.CancelledError:
        if not seen.done():
            seen.cancel()
        with suppress(BaseException):
            await seen
        raise
    finally:
        if not seen.cancelled():
            await state.wait_seen()


async def finish(bot: Bot, message: Message, saved: bool) -> None:
    await react(bot, message, SAVED if saved else None)
