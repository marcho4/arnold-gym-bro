"""Puts views into the chat. Only one working card stays: a new one replaces the last.

Buttons edit the message they belong to. A new live view from a typed or spoken
message is sent at the bottom, and the previous live message is deleted, so the
chat does not fill up with copies of the same card.
"""

from __future__ import annotations

import logging
from contextlib import suppress

from aiogram import Bot
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.types import LinkPreviewOptions, Message

from ...application.chat import ChatService
from ...application.views import Outcome
from .render import Rendered, render

log = logging.getLogger(__name__)
CHUNK = 3500
NO_PREVIEW = LinkPreviewOptions(is_disabled=True)


def split(text: str, limit: int = CHUNK) -> list[str]:
    """Long text in parts below Telegram's limit, breaking at line ends when possible."""
    text = text.rstrip()
    parts = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        cut = cut if cut > 0 else limit
        parts.append(text[:cut])
        text = text[cut:].lstrip("\n")
    return [*parts, text] if text else parts or [""]


class Messenger:
    def __init__(self, chat: ChatService):
        self.chat = chat

    async def show(
        self, bot: Bot, chat_id: int, user_id: int, outcome: Outcome, *, edit: int | None = None
    ) -> None:
        for view in outcome.views:
            rendered = render(view)
            if view.live and edit is not None:
                target, edit = edit, None
                if await self._edit(bot, chat_id, target, rendered):
                    continue
            sent = await self._send(bot, chat_id, rendered)
            if view.live:
                previous = await self.chat.swap_live_message(user_id, sent.message_id)
                if previous is not None:
                    with suppress(TelegramAPIError):
                        await bot.delete_message(chat_id=chat_id, message_id=previous)

    async def _send(self, bot: Bot, chat_id: int, rendered: Rendered) -> Message:
        parts = split(rendered.text) if not rendered.html else [rendered.text]
        for part in parts[:-1]:
            await bot.send_message(
                chat_id, part, parse_mode=None, link_preview_options=NO_PREVIEW
            )
        return await bot.send_message(
            chat_id,
            parts[-1],
            parse_mode="HTML" if rendered.html else None,
            reply_markup=rendered.markup,
            link_preview_options=NO_PREVIEW,
        )

    async def _edit(self, bot: Bot, chat_id: int, message_id: int, rendered: Rendered) -> bool:
        try:
            await bot.edit_message_text(
                text=rendered.text,
                chat_id=chat_id,
                message_id=message_id,
                parse_mode="HTML" if rendered.html else None,
                reply_markup=rendered.markup,
                link_preview_options=NO_PREVIEW,
            )
        except TelegramBadRequest as error:
            if "not modified" in str(error).lower():
                return True
            log.info("edit_failed error=%s", type(error).__name__)
            return False
        except TelegramAPIError as error:
            log.info("edit_failed error=%s", type(error).__name__)
            return False
        return True
