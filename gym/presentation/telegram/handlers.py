import logging
from collections.abc import Callable
from contextlib import suppress
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from aiogram import Bot, F, Router
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command, CommandObject
from aiogram.types import CallbackQuery, ErrorEvent, Message, Update
from aiogram.utils.chat_action import ChatActionSender

from ...application.access import AccessService
from ...application.chat import ChatService
from ...application.views import (
    CancelPending,
    ListDays,
    ListExercises,
    MessageView,
    OpenDay,
    OpenProfile,
    Outcome,
    Undo,
    UserAction,
)
from . import status
from .callbacks import decode
from .filters import IsAdmin
from .messenger import Messenger, safe_error
from .voice import VoiceReader

log = logging.getLogger(__name__)
Clock = Callable[[], datetime]

VOICE_FAILED = (
    "Не удалось распознать голосовое. Отправьте ещё раз (до 90 секунд) или напишите текстом."
)
UNSUPPORTED = "Пришлите текст или голосовое: например, «жим лёжа 60 на 12»."
UNKNOWN_COMMAND = "Такой команды нет. Список — в меню слева от поля ввода или /help."
FAILED = "Что-то пошло не так. Попробуйте ещё раз."


class ChatHandlers:
    def __init__(
        self,
        chat: ChatService,
        voice: VoiceReader,
        messenger: Messenger,
        zone: ZoneInfo,
        clock: Clock,
    ):
        self.chat, self.voice, self.messenger = chat, voice, messenger
        self.zone, self.clock = zone, clock

    def register(self, router: Router) -> None:
        router.message.register(self.on_help, Command("start", "help", ignore_case=True))
        router.message.register(self.on_today, Command("today", ignore_case=True))
        router.message.register(self.on_yesterday, Command("yesterday", ignore_case=True))
        router.message.register(self.on_days, Command("days", "history", ignore_case=True))
        router.message.register(self.on_exercises, Command("exercises", ignore_case=True))
        router.message.register(self.on_profile, Command("profile", ignore_case=True))
        router.message.register(self.on_undo, Command("undo", ignore_case=True))
        router.message.register(self.on_cancel, Command("cancel", ignore_case=True))
        router.message.register(self.on_unknown_command, F.text.startswith("/"))
        router.message.register(self.on_voice, F.voice)
        router.message.register(self.on_text, F.text)
        router.message.register(self.on_unsupported)
        router.callback_query.register(self.on_button)

    def _day(self, message: Message) -> date:
        return message.date.astimezone(self.zone).date()

    def _now(self) -> date:
        return self.clock().astimezone(self.zone).date()

    async def _show(self, bot: Bot, message: Message, outcome: Outcome) -> None:
        await self.messenger.show(bot, message.chat.id, message.from_user.id, outcome)

    async def on_help(self, message: Message, bot: Bot) -> None:
        await self._show(bot, message, await self.chat.help())

    async def _command(self, message: Message, bot: Bot, update: Update, action: UserAction):
        async with status.working(bot, message):
            outcome = await self.chat.handle_action(
                update.update_id, message.from_user.id, action, self._day(message),
                source="command",
            )
        await self._show(bot, message, outcome)
        await status.finish(bot, message, outcome.saved)

    async def on_today(self, message: Message, bot: Bot, event_update: Update) -> None:
        await self._command(message, bot, event_update, OpenDay())

    async def on_yesterday(self, message: Message, bot: Bot, event_update: Update) -> None:
        yesterday = self._day(message) - timedelta(days=1)
        await self._command(message, bot, event_update, OpenDay(yesterday))

    async def on_days(self, message: Message, bot: Bot, event_update: Update) -> None:
        await self._command(message, bot, event_update, ListDays())

    async def on_exercises(self, message: Message, bot: Bot, event_update: Update) -> None:
        await self._command(message, bot, event_update, ListExercises())

    async def on_profile(
        self, message: Message, bot: Bot, command: CommandObject, event_update: Update
    ) -> None:
        text = (command.args or "").strip()
        if text:  # «/profile рост 180»
            await self._text(message, bot, event_update, text, about_me=True)
        else:
            await self._command(message, bot, event_update, OpenProfile())

    async def on_undo(self, message: Message, bot: Bot, event_update: Update) -> None:
        await self._command(message, bot, event_update, Undo())

    async def on_cancel(self, message: Message, bot: Bot, event_update: Update) -> None:
        await self._command(message, bot, event_update, CancelPending())

    async def on_unknown_command(self, message: Message, bot: Bot) -> None:
        await self._show(bot, message, Outcome((MessageView(UNKNOWN_COMMAND, live=True),)))

    async def on_unsupported(self, message: Message, bot: Bot) -> None:
        await self._show(bot, message, Outcome((MessageView(UNSUPPORTED, live=True),)))

    async def on_text(self, message: Message, bot: Bot, event_update: Update) -> None:
        await self._text(message, bot, event_update, message.text)

    async def _text(
        self, message: Message, bot: Bot, update: Update, text: str, *, about_me: bool = False
    ) -> None:
        async with status.working(bot, message):
            outcome = await self.chat.handle_text(
                update.update_id, message.from_user.id, text, self._day(message),
                about_me=about_me,
            )
        await self._show(bot, message, outcome)
        await status.finish(bot, message, outcome.saved)

    async def on_voice(self, message: Message, bot: Bot, event_update: Update) -> None:
        update_id, user_id, day = event_update.update_id, message.from_user.id, self._day(message)
        async with status.working(bot, message):
            # A redelivered update must not download and transcribe the voice again.
            outcome = await self.chat.replay(update_id, user_id, day)
            if outcome is None:
                try:
                    text = await self.voice.transcribe(bot, message.voice)
                except VoiceReader.ERRORS as error:
                    log.info("voice_failed %s", safe_error(error))
                    outcome = await self.chat.fail(update_id, user_id, day, VOICE_FAILED, "voice")
                else:
                    outcome = await self.chat.handle_text(
                        update_id, user_id, text, day, source="voice", transcript=text
                    )
        await self._show(bot, message, outcome)
        await status.finish(bot, message, outcome.saved)

    async def on_button(self, query: CallbackQuery, bot: Bot, event_update: Update) -> None:
        with suppress(TelegramAPIError):
            await query.answer()  # Stop the spinner even if the work below fails.
        chat_id = query.message.chat.id
        # A callback has no timestamp, and the message it is attached to can be old.
        async with ChatActionSender.typing(bot=bot, chat_id=chat_id):
            outcome = await self.chat.handle_action(
                event_update.update_id, query.from_user.id, decode(query.data), self._now()
            )
        await self.messenger.show(
            bot, chat_id, query.from_user.id, outcome, edit=query.message.message_id
        )


class AdminHandlers:
    """Whitelist management: /allow, /deny, /users."""

    COMMANDS = ("allow", "deny", "users")

    def __init__(self, access: AccessService):
        self.access = access

    def register(self, router: Router) -> None:
        admin = IsAdmin(self.access)
        router.message.register(self.users, Command("users", ignore_case=True), admin)
        router.message.register(self.allow, Command("allow", ignore_case=True), admin)
        router.message.register(self.deny, Command("deny", ignore_case=True), admin)
        router.message.register(self.not_admin, Command(*self.COMMANDS, ignore_case=True))

    async def allow(self, message: Message, command: CommandObject) -> None:
        target = await self._target(message, command)
        if target is None:
            return
        if self.access.is_admin(target):
            reply = f"{target} — администратор, доступ уже есть."
        elif await self.access.allow(target, added_by=message.from_user.id):
            reply = f"Готово: {target} может пользоваться ботом."
        else:
            reply = f"У {target} уже есть доступ."
        await message.answer(reply)

    async def deny(self, message: Message, command: CommandObject) -> None:
        target = await self._target(message, command)
        if target is None:
            return
        if self.access.is_admin(target):
            reply = f"{target} — администратор. Уберите его из ADMIN_IDS в .env."
        elif await self.access.deny(target):
            reply = f"Доступ для {target} закрыт. Записи дневника сохранены."
        else:
            reply = f"{target} не было в списке."
        await message.answer(reply)

    async def users(self, message: Message) -> None:
        friends = await self.access.friends()
        lines = ["Администраторы:", *(f"• {a}" for a in sorted(self.access.admins))]
        lines.append("Друзья:" if friends else "Друзей пока нет. Добавьте: /allow <Telegram ID>")
        lines += [f"• {friend}" for friend in friends]
        await message.answer("\n".join(lines))

    async def not_admin(self, message: Message) -> None:
        await message.answer("Эта команда доступна только администратору.")

    @staticmethod
    async def _target(message: Message, command: CommandObject) -> int | None:
        """The single Telegram ID argument, or a usage hint and None."""
        args = (command.args or "").split()
        name = "/" + command.command.lower()
        if len(args) != 1 or not args[0].lstrip("-").isdigit():
            await message.answer(f"Использование: {name} <Telegram ID>, например {name} 123456789")
            return None
        target = int(args[0])
        if target <= 0:
            await message.answer("Telegram ID пользователя — положительное число.")
            return None
        return target


async def on_error(event: ErrorEvent, bot: Bot) -> bool:
    """Log safe error metadata (transport errors may carry message text) and tell the user."""
    log.warning(
        "update_failed update_id=%d %s", event.update.update_id, safe_error(event.exception)
    )
    update = event.update
    chat = (
        update.message.chat if update.message
        else update.callback_query.message.chat
        if update.callback_query and update.callback_query.message else None
    )
    if chat is not None and chat.type == "private":
        with suppress(Exception):
            await bot.send_message(chat.id, FAILED)
    return True
