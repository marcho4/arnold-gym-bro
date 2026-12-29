import logging
from contextlib import suppress

from aiogram import Bot
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.types import LinkPreviewOptions, Message

from ...application.chat import ChatService
from ...application.tracing import span
from ...application.views import Outcome
from .render import Rendered, render

log = logging.getLogger(__name__)
CHUNK = 3500
NO_PREVIEW = LinkPreviewOptions(is_disabled=True)


def safe_error(error: BaseException) -> str:
    """Safe exception metadata for logs: class names and Telegram API metadata only."""
    parts = [f"error={type(error).__name__}"]
    if error.__cause__ is not None:
        parts.append(f"cause={type(error.__cause__).__name__}")
    if isinstance(error, TelegramAPIError):
        method = getattr(error, "method", None)
        if method is not None:
            api_method = getattr(method, "__api_method__", None)
            name = (
                api_method
                if isinstance(api_method, str) and api_method
                else type(method).__name__
            )
            parts.append(f"method={name}")
        status_code = getattr(error, "status_code", None)
        if isinstance(status_code, int) and not isinstance(status_code, bool):
            parts.append(f"status_code={status_code}")
    return " ".join(parts)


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


async def delete_message(bot: Bot, chat_id: int, message_id: int) -> None:
    """Remove a superseded live message; harmless if already gone or too old."""
    with suppress(TelegramAPIError):
        await bot.delete_message(chat_id=chat_id, message_id=message_id)


class Messenger:
    def __init__(self, chat: ChatService):
        self.chat = chat

    async def show(
        self,
        bot: Bot,
        chat_id: int,
        user_id: int,
        outcome: Outcome,
        *,
        edit: int | None = None,
        defer_deletes: list[int] | None = None,
    ) -> None:
        for view in outcome.views:
            with span("show", view=type(view).__name__):
                rendered = render(view)
                if view.live and edit is not None:
                    target, edit = edit, None
                    if await self._edit(bot, chat_id, target, rendered):
                        continue
                sent = await self._send(bot, chat_id, rendered)
                if view.live:
                    previous = await self.chat.swap_live_message(user_id, sent.message_id)
                    if previous is not None:
                        if defer_deletes is not None:
                            defer_deletes.append(previous)
                        else:
                            await delete_message(bot, chat_id, previous)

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
            log.info("edit_failed %s", safe_error(error))
            return False
        except TelegramAPIError as error:
            log.info("edit_failed %s", safe_error(error))
            return False
        return True
