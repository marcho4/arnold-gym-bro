import asyncio
import logging
from contextlib import suppress
from datetime import date, datetime
from zoneinfo import ZoneInfo

from aiogram import Bot, F, Router
from aiogram.exceptions import TelegramAPIError
from aiogram.types import BufferedInputFile, CallbackQuery
from aiogram.utils.chat_action import ChatActionSender

from ...application.share import ShareService
from ...application.tracing import span
from ..share.image import draw
from .callbacks import ShareData
from .messenger import safe_error

log = logging.getLogger(__name__)

PREPARING = "📸 Готовлю картинку…"
NOTHING = "В этот день нет рабочих подходов — делиться пока нечем."
FAILED = "Не получилось нарисовать картинку. Попробуйте ещё раз."


class ShareHandlers:
    """The «📸 Поделиться» button: a story picture of the day, sent as a separate photo.

    The photo is not the live card: it stays in the chat like a coach answer and the
    card it was asked from is left as it is.
    """

    def __init__(self, shares: ShareService, zone: ZoneInfo, clock):
        self.shares, self.zone, self.clock = shares, zone, clock

    def register(self, router: Router) -> None:
        router.callback_query.register(self.on_button, F.data.startswith("s:"))

    def _today(self) -> date:
        now: datetime = self.clock()
        return now.astimezone(self.zone).date()

    async def on_button(self, query: CallbackQuery, bot: Bot) -> None:
        with suppress(TelegramAPIError):
            await query.answer(PREPARING)
        chat_id, user_id = query.message.chat.id, query.from_user.id
        try:
            code = ShareData.unpack(query.data or "").day
            day = date(code // 10000, code // 100 % 100, code % 100)
        except (ValueError, TypeError):
            day = self._today()
        async with ChatActionSender.upload_photo(bot=bot, chat_id=chat_id):
            with span("share.card"):
                card = await self.shares.card(user_id, day, self._today())
            if card is None:
                await bot.send_message(chat_id, NOTHING)
                return
            try:
                with span("share.draw"):
                    picture = await asyncio.to_thread(draw, card)
            except Exception as error:  # a drawing bug must not look like silence
                log.warning("share_draw_failed %s", safe_error(error))
                await bot.send_message(chat_id, FAILED)
                return
            await bot.send_photo(
                chat_id, BufferedInputFile(picture, filename=f"arnold-{card.date}.jpg")
            )
