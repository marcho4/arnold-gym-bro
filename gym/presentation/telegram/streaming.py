import asyncio
import logging
import time
from collections.abc import Callable

from aiogram import Bot
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest, TelegramRetryAfter

from .messenger import CHUNK, NO_PREVIEW, safe_error, split

log = logging.getLogger(__name__)
STREAM_LIMIT = CHUNK - 100


class CoachStream:
    """Streams incremental coach text to Telegram with rate-limited edits."""

    def __init__(
        self,
        bot: Bot,
        chat_id: int,
        min_initial_chars: int = 40,
        min_delta_chars: int = 40,
        edit_interval: float = 0.9,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.bot = bot
        self.chat_id = chat_id
        self.min_initial_chars = min_initial_chars
        self.min_delta_chars = min_delta_chars
        self.edit_interval = edit_interval
        self._clock = clock
        self.message_id: int | None = None
        self._last_sent: str = ""
        self._first_chunk_at: float | None = None
        self._last_flush: float = float("-inf")
        self._pause_until: float = float("-inf")
        self._capped = False
        self._finalized = False
        self._lock = asyncio.Lock()

    @property
    def started(self) -> bool:
        return self.message_id is not None

    async def on_chunk(self, text: str) -> None:
        if not text or not text.strip():
            return
        preview = text.rstrip()
        async with self._lock:
            if self._finalized or self._capped:
                return
            now = self._clock()
            if now < self._pause_until:
                return
            if self.message_id is None:
                if self._first_chunk_at is None:
                    self._first_chunk_at = now
                if (
                    len(preview) < self.min_initial_chars
                    and (now - self._first_chunk_at) < self.edit_interval
                ):
                    return
                capped = len(preview) > STREAM_LIMIT
                if capped:
                    preview = split(preview, STREAM_LIMIT)[0]
                try:
                    sent = await self.bot.send_message(
                        self.chat_id,
                        preview,
                        parse_mode=None,
                        link_preview_options=NO_PREVIEW,
                    )
                except TelegramRetryAfter as error:
                    self._pause_until = self._clock() + max(0.0, float(error.retry_after))
                    log.info("coach_stream_retry %s", safe_error(error))
                    return
                except TelegramAPIError as error:
                    self._pause_until = self._clock() + self.edit_interval
                    log.info("coach_stream_send_failed %s", safe_error(error))
                    return
                self.message_id = sent.message_id
                self._last_sent = preview
                self._last_flush = self._clock()
                self._capped = capped
                return

            if len(preview) > STREAM_LIMIT:
                self._capped = True
                return
            if (now - self._last_flush) < self.edit_interval:
                return
            if preview.startswith(self._last_sent):
                if (len(preview) - len(self._last_sent)) < self.min_delta_chars:
                    return
            elif len(preview) < self.min_initial_chars:
                return
            if preview == self._last_sent:
                return
            try:
                await self.bot.edit_message_text(
                    text=preview,
                    chat_id=self.chat_id,
                    message_id=self.message_id,
                    parse_mode=None,
                    link_preview_options=NO_PREVIEW,
                )
            except TelegramRetryAfter as error:
                self._pause_until = self._clock() + max(0.0, float(error.retry_after))
                log.info("coach_stream_retry %s", safe_error(error))
                return
            except TelegramBadRequest as error:
                if "not modified" in str(error).lower():
                    self._last_sent = preview
                    self._last_flush = self._clock()
                    return
                self._pause_until = self._clock() + self.edit_interval
                log.info("coach_stream_edit_failed %s", safe_error(error))
                return
            except TelegramAPIError as error:
                self._pause_until = self._clock() + self.edit_interval
                log.info("coach_stream_edit_failed %s", safe_error(error))
                return
            self._last_sent = preview
            self._last_flush = self._clock()

    async def finalize(self, final_text: str) -> bool:
        async with self._lock:
            self._finalized = True
            if self.message_id is None:
                return False
            parts = split(final_text)
            if parts[0] != self._last_sent:
                try:
                    await self.bot.edit_message_text(
                        text=parts[0],
                        chat_id=self.chat_id,
                        message_id=self.message_id,
                        parse_mode=None,
                        link_preview_options=NO_PREVIEW,
                    )
                except TelegramBadRequest as error:
                    if "not modified" not in str(error).lower():
                        log.info("coach_stream_finalize_failed %s", safe_error(error))
                        return False
                except TelegramAPIError as error:
                    log.info("coach_stream_finalize_failed %s", safe_error(error))
                    return False
                self._last_sent = parts[0]
            for part in parts[1:]:
                await self.bot.send_message(
                    self.chat_id,
                    part,
                    parse_mode=None,
                    link_preview_options=NO_PREVIEW,
                )
            return True
