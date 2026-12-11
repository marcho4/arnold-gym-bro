"""Downloading a Telegram voice note within size limits and turning it into text."""

from io import BytesIO

from aiohttp import ClientError
from aiogram import Bot
from aiogram.exceptions import TelegramAPIError
from aiogram.types import Voice

from ..ai import AIError, MAX_VOICE_BYTES, MAX_VOICE_SECONDS, VoiceError
from .protocols import Transcriber


class LimitedBuffer(BytesIO):
    """An in-memory file that refuses to grow past the voice size limit."""

    def write(self, data: bytes) -> int:
        if self.tell() + len(data) > MAX_VOICE_BYTES:
            raise VoiceError("voice_size")
        return super().write(data)


class VoiceTranscriber:
    """Checks metadata, downloads the file and asks the speech service for text."""

    # Every failure a user can fix by resending or typing instead.
    ERRORS = (AIError, TelegramAPIError, ClientError, OSError, TimeoutError)
    DOWNLOAD_TIMEOUT = 30

    def __init__(self, speech: Transcriber):
        self.speech = speech

    async def transcribe(self, bot: Bot, voice: Voice) -> str:
        self._check(voice)
        return await self.speech.transcribe(await self._download(bot, voice))

    @staticmethod
    def _check(voice: Voice) -> None:
        if voice.duration > MAX_VOICE_SECONDS or (voice.file_size or 0) > MAX_VOICE_BYTES:
            raise VoiceError("voice_metadata")

    async def _download(self, bot: Bot, voice: Voice) -> bytes:
        remote = await bot.get_file(voice.file_id)
        if not remote.file_path or (remote.file_size or 0) > MAX_VOICE_BYTES:
            raise VoiceError("file_metadata")
        with LimitedBuffer() as buffer:
            await bot.download_file(
                remote.file_path, destination=buffer, timeout=self.DOWNLOAD_TIMEOUT
            )
            return buffer.getvalue()
