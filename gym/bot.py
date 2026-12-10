"""Private Telegram transport and long-polling entry point."""

import asyncio
import logging
from datetime import datetime, timezone
from io import BytesIO

import httpx
from aiohttp import ClientError
from aiogram import Bot, Dispatcher, Router
from aiogram.exceptions import TelegramAPIError
from aiogram.types import (
    CallbackQuery,
    ErrorEvent,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    MaybeInaccessibleMessage,
    Message,
    Update,
)
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from .access import DENIED, Access
from .ai import AI, AIError, MAX_VOICE_BYTES, MAX_VOICE_SECONDS, VoiceError
from .config import Settings, database_url
from .dialog import DialogService
from .trainer import FitnessAI, TrainerService

log = logging.getLogger(__name__)


class VoiceBuffer(BytesIO):
    def write(self, data: bytes) -> int:
        if self.tell() + len(data) > MAX_VOICE_BYTES:
            raise VoiceError("voice_size")
        return super().write(data)


async def send_result(message: MaybeInaccessibleMessage, result: dict):
    if "messages" in result:
        for reply in result["messages"]:
            await send_result(message, reply)
        return
    buttons = [
        [InlineKeyboardButton(text=item["text"], callback_data=item["data"]) for item in row]
        for row in result["buttons"]
    ]
    # A note may end in newlines. Without trimming, the split can leave an
    # empty final message, which Telegram rejects before attaching the buttons.
    text = result["text"].rstrip()
    # Leave room for non-BMP characters, and keep set rows together when possible.
    while len(text) > 2000:
        split = text.rfind("\n", 0, 2000)
        split = split if split > 0 else 2000
        await message.answer(text[:split])
        text = text[split:].lstrip("\n")
    await message.answer(
        text, reply_markup=InlineKeyboardMarkup(inline_keyboard=buttons) if buttons else None
    )


def dispatcher(dialog, ai, zone, access: Access, now=lambda: datetime.now(timezone.utc)):
    router = Router()

    @router.message()
    async def on_message(message: Message, bot: Bot, event_update: Update):
        if (
            message.chat.type != "private"
            or not message.from_user
            or message.from_user.id != message.chat.id
        ):
            return
        owner = message.from_user.id
        if not await access.is_allowed(owner):
            log.info("access_denied")
            await message.answer(DENIED.format(id=owner))
            return
        if message.text:
            reply = await access.handle_command(owner, message.text)
            if reply is not None:
                await message.answer(reply)
                return
        uid = event_update.update_id
        day = message.date.astimezone(zone).date()
        if message.voice:
            result = await dialog.replay(uid, owner)
            if result is None:
                voice = message.voice
                try:
                    if (
                        voice.duration > MAX_VOICE_SECONDS
                        or (voice.file_size or 0) > MAX_VOICE_BYTES
                    ):
                        raise VoiceError("voice_metadata")
                    with VoiceBuffer() as buffer:
                        remote = await bot.get_file(voice.file_id)
                        if not remote.file_path or (remote.file_size or 0) > MAX_VOICE_BYTES:
                            raise VoiceError("file_metadata")
                        await bot.download_file(remote.file_path, destination=buffer, timeout=30)
                        text = await ai.transcribe(buffer.getvalue())
                except (AIError, TelegramAPIError, ClientError, OSError, TimeoutError) as error:
                    log.info("voice_failed error=%s", type(error).__name__)
                    result = await dialog.handle_failure(
                        uid,
                        owner,
                        day,
                        "Не удалось принять голосовое. Отправьте ещё раз (до 90 секунд и 8 МиБ) или напишите текстом.",
                    )
                else:
                    result = await dialog.handle_input(uid, owner, day, text, "voice")
        elif message.text:
            result = await dialog.handle_input(uid, owner, day, message.text, "text")
        else:
            await message.answer("Продиктуйте подходы голосовым сообщением или напишите текстом.")
            return
        await send_result(message, result)

    @router.callback_query()
    async def on_callback(query: CallbackQuery, event_update: Update):
        # CallbackQuery has no timestamp. The attached message can be days old.
        day = now().astimezone(zone).date()
        try:
            await query.answer()
        except TelegramAPIError:
            pass  # An expired spinner does not prevent replay of a committed response.
        # Telegram may attach an InaccessibleMessage (chat and id only). The button
        # data is still valid, and the reply goes to the same private chat.
        message = query.message
        if message is None or message.chat.type != "private" or not query.data:
            return
        if message.chat.id != query.from_user.id:
            return
        if not await access.is_allowed(query.from_user.id):
            return
        result = await dialog.handle_callback(
            event_update.update_id, query.from_user.id, day, query.data
        )
        await send_result(message, result)

    @router.errors()
    async def on_error(event: ErrorEvent):
        # Exceptions from transports may contain URLs or the outgoing message.
        log.warning(
            "update_failed update_id=%d error=%s",
            event.update.update_id,
            type(event.exception).__name__,
        )
        return True

    dp = Dispatcher(disable_fsm=True)
    dp.include_router(router)
    return dp


async def main():
    settings = Settings.load()
    if not settings.telegram_token or not settings.llm_api_key:
        raise SystemExit("Заполните TELEGRAM_BOT_TOKEN и LLM_API_KEY в .env.")
    if not settings.admin_ids:
        # The bot still answers with the sender's ID so the owner can find theirs.
        log.warning("ADMIN_IDS is empty: every user is denied")
    engine = create_async_engine(database_url(), pool_pre_ping=True)
    try:
        async with httpx.AsyncClient() as client, Bot(settings.telegram_token) as bot:
            ai = AI(client, settings)
            sessions = async_sessionmaker(engine, expire_on_commit=False)
            journal = DialogService(sessions, ai.parse)
            dialog = TrainerService(journal, FitnessAI(client, settings))
            access = Access(sessions, settings.admin_ids)
            dp = dispatcher(dialog, ai, settings.timezone, access)
            await dp.start_polling(
                bot,
                handle_as_tasks=False,
                close_bot_session=False,
                allowed_updates=["message", "callback_query"],
            )
    finally:
        await engine.dispose()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    asyncio.run(main())
