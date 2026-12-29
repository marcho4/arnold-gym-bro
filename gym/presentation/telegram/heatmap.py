import asyncio
import logging
from datetime import date
from zoneinfo import ZoneInfo

from aiogram import Bot, Router
from aiogram.filters import Command
from aiogram.types import BufferedInputFile, Message
from aiogram.utils.chat_action import ChatActionSender

from ...application.heatmap import HeatmapService
from ...application.tracing import span
from ..share.heatmap import draw_heatmap
from .messenger import safe_error

log = logging.getLogger(__name__)

NOTHING = (
    "За последние 18 недель нет тренировок с подходами. Запишите первую — "
    "например «жим лёжа 60 на 12» — и карта прогресса начнёт заполняться."
)
FAILED = "Не получилось нарисовать карту прогресса. Попробуйте ещё раз: /hitmap"


class HeatmapHandlers:
    """/hitmap: the progress heatmap as a separate photo, like the share picture.

    It is not the live card: the card in the chat is left as it is.
    """

    def __init__(self, heatmaps: HeatmapService, zone: ZoneInfo, clock):
        self.heatmaps, self.zone, self.clock = heatmaps, zone, clock

    def register(self, router: Router) -> None:
        router.message.register(self.on_command, Command("hitmap", "heatmap", ignore_case=True))

    def _today(self) -> date:
        return self.clock().astimezone(self.zone).date()

    async def on_command(self, message: Message, bot: Bot) -> None:
        chat_id = message.chat.id
        async with ChatActionSender.upload_photo(bot=bot, chat_id=chat_id):
            with span("heatmap.card"):
                card = await self.heatmaps.card(message.from_user.id, self._today())
            if card is None:
                await bot.send_message(chat_id, NOTHING)
                return
            try:
                with span("heatmap.draw"):
                    picture = await asyncio.to_thread(draw_heatmap, card)
            except Exception as error:  # a drawing bug must not look like silence
                log.warning("heatmap_draw_failed %s", safe_error(error))
                await bot.send_message(chat_id, FAILED)
                return
            await bot.send_photo(
                chat_id, BufferedInputFile(picture, filename=f"arnold-progress-{card.today}.png")
            )
