"""Inline keyboard buttons on journal cards."""

from contextlib import suppress
from zoneinfo import ZoneInfo

from aiogram import Router
from aiogram.exceptions import TelegramAPIError
from aiogram.types import CallbackQuery, Update

from ..protocols import Clock, Dialog
from ..replies import ResultSender
from .base import HandlerGroup


class ButtonHandlers(HandlerGroup):
    def __init__(self, dialog: Dialog, sender: ResultSender, zone: ZoneInfo, clock: Clock):
        self.dialog, self.sender, self.zone, self.clock = dialog, sender, zone, clock
        super().__init__()

    def register(self, router: Router) -> None:
        router.callback_query.register(self.on_button)

    async def on_button(self, query: CallbackQuery, event_update: Update) -> None:
        # CallbackQuery has no timestamp, and the attached message can be days old.
        day = self.clock().astimezone(self.zone).date()
        with suppress(TelegramAPIError):
            await query.answer()  # An expired spinner does not prevent the reply.
        result = await self.dialog.handle_callback(
            event_update.update_id, query.from_user.id, day, query.data
        )
        await self.sender.send(query.message, result)
