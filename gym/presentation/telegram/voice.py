from io import BytesIO

from aiogram import Bot
from aiogram.exceptions import TelegramAPIError
from aiogram.types import Voice
from aiohttp import ClientError

from ...application.ports import MAX_VOICE_BYTES, MAX_VOICE_SECONDS, SpeechError, SpeechToText
from ...application.tracing import span


class LimitedBuffer(BytesIO):
    """An in-memory file that refuses to grow past the voice size limit."""

    def write(self, data: bytes) -> int:
        if self.tell() + len(data) > MAX_VOICE_BYTES:
            raise SpeechError("voice_size")
        return super().write(data)


class VoiceReader:
    # Every failure a user can fix by resending or typing instead.
    ERRORS = (SpeechError, TelegramAPIError, ClientError, OSError, TimeoutError)
    DOWNLOAD_TIMEOUT = 30

    def __init__(self, speech: SpeechToText):
        self.speech = speech

    async def transcribe(self, bot: Bot, voice: Voice) -> str:
        if voice.duration > MAX_VOICE_SECONDS or (voice.file_size or 0) > MAX_VOICE_BYTES:
            raise SpeechError("voice_metadata")
        remote = await bot.get_file(voice.file_id)
        if not remote.file_path or (remote.file_size or 0) > MAX_VOICE_BYTES:
            raise SpeechError("file_metadata")
        with LimitedBuffer() as buffer:
            with span("tg.download") as download:
                await bot.download_file(
                    remote.file_path, destination=buffer, timeout=self.DOWNLOAD_TIMEOUT
                )
                audio = buffer.getvalue()
                download.set(bytes=len(audio))
        return await self.speech.transcribe(audio)
