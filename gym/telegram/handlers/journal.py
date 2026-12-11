"""Text and voice messages for the workout journal and the coach."""

import logging
from datetime import date
from zoneinfo import ZoneInfo

from aiogram import Bot, F, Router
from aiogram.types import Message, Update

from ..protocols import Dialog, Result
from ..replies import ResultSender
from ..voice import VoiceTranscriber
from .base import HandlerGroup

log = logging.getLogger(__name__)

VOICE_FAILED = (
    "Не удалось принять голосовое. Отправьте ещё раз (до 90 секунд и 8 МиБ) или напишите текстом."
)
UNSUPPORTED = "Продиктуйте подходы голосовым сообщением или напишите текстом."


class JournalHandlers(HandlerGroup):
    def __init__(
        self, dialog: Dialog, voice: VoiceTranscriber, sender: ResultSender, zone: ZoneInfo
    ):
        self.dialog, self.voice, self.sender, self.zone = dialog, voice, sender, zone
        super().__init__()

    def register(self, router: Router) -> None:
        router.message.register(self.on_voice, F.voice)
        router.message.register(self.on_text, F.text)
        router.message.register(self.on_unsupported)

    async def on_text(self, message: Message, event_update: Update) -> None:
        result = await self.dialog.handle_input(
            event_update.update_id, message.from_user.id, self._day(message), message.text, "text"
        )
        await self.sender.send(message, result)

    async def on_voice(self, message: Message, bot: Bot, event_update: Update) -> None:
        uid, owner = event_update.update_id, message.from_user.id
        # A retried update must not download and transcribe the voice again.
        result = await self.dialog.replay(uid, owner)
        if result is None:
            result = await self._handle_voice(message, bot, uid, owner)
        await self.sender.send(message, result)

    async def on_unsupported(self, message: Message) -> None:
        await message.answer(UNSUPPORTED)

    async def _handle_voice(self, message: Message, bot: Bot, uid: int, owner: int) -> Result:
        day = self._day(message)
        try:
            text = await self.voice.transcribe(bot, message.voice)
        except VoiceTranscriber.ERRORS as error:
            log.info("voice_failed error=%s", type(error).__name__)
            return await self.dialog.handle_failure(uid, owner, day, VOICE_FAILED)
        return await self.dialog.handle_input(uid, owner, day, text, "voice")

    def _day(self, message: Message) -> date:
        return message.date.astimezone(self.zone).date()
