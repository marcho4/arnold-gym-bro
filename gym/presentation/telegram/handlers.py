import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable
from contextlib import nullcontext, suppress
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from aiogram import Bot, F, Router
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command, CommandObject
from aiogram.types import CallbackQuery, ErrorEvent, Message, Update
from aiogram.utils.chat_action import ChatActionSender

from ...application.access import AccessService
from ...application.chat import ChatService
from ...application.tracing import annotate, span
from ...application.views import (
    CancelPending,
    ChooseOption,
    ListDays,
    ListExercises,
    MessageView,
    OpenDay,
    OpenProfile,
    Outcome,
    Undo,
    UserAction,
    View,
)
from . import status
from .callbacks import decode
from .filters import IsAdmin
from .messenger import Messenger, delete_message, safe_error
from .streaming import CoachStream
from .voice import VoiceReader

log = logging.getLogger(__name__)
Clock = Callable[[], datetime]
EarlyViewCallback = Callable[[View, bool], Awaitable[None]]
CoachChunkCallback = Callable[[str], Awaitable[None]]

VOICE_FAILED = (
    "Не удалось распознать голосовое. Отправьте ещё раз (до 90 секунд) или напишите текстом."
)
UNSUPPORTED = "Пришлите текст или голосовое: например, «жим лёжа 60 на 12»."
UNKNOWN_COMMAND = "Такой команды нет. Список — в меню слева от поля ввода или /help."
FAILED = "Что-то пошло не так. Попробуйте ещё раз."
# A tapped answer may or may not need a model; an instant one finishes before typing starts.
CHOICE_TYPING_DELAY = 1.0


def _supported_kwargs(fn: Callable[..., Any]) -> frozenset[str] | None:
    """Return accepted keyword parameter names, or None when fn accepts **kwargs."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return frozenset()
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return None
    return frozenset(
        p.name
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    )


class ChatHandlers:
    def __init__(
        self,
        chat: ChatService,
        voice: VoiceReader,
        messenger: Messenger,
        zone: ZoneInfo,
        clock: Clock,
        stream_coach: bool = True,
    ):
        self.chat, self.voice, self.messenger = chat, voice, messenger
        self.zone, self.clock, self.stream_coach = zone, clock, stream_coach
        self._handle_text_kwargs = (
            _supported_kwargs(chat.handle_text) if hasattr(chat, "handle_text") else frozenset()
        )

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

    @staticmethod
    async def _cleanup(
        bot: Bot,
        message: Message,
        deletes: list[int],
        saved: bool,
        *,
        finish_reaction: bool = True,
    ) -> None:
        tasks: list[Awaitable[None]] = [
            delete_message(bot, message.chat.id, mid) for mid in deletes
        ]
        if finish_reaction:
            tasks.append(status.finish(bot, message, saved))
        with span("cleanup"):
            if len(tasks) == 1:
                await tasks[0]
            elif tasks:
                await asyncio.gather(*tasks)

    async def _call_handle_text(
        self,
        update_id: int,
        user_id: int,
        text: str,
        today: date,
        *,
        source: str = "text",
        transcript: str | None = None,
        about_me: bool = False,
        skip_replay: bool = False,
        on_early_view: EarlyViewCallback | None = None,
        on_coach_chunk: CoachChunkCallback | None = None,
    ) -> Outcome:
        kwargs: dict[str, Any] = {}
        if source != "text":
            kwargs["source"] = source
        if transcript is not None:
            kwargs["transcript"] = transcript
        optional: dict[str, Any] = {}
        if about_me:
            optional["about_me"] = True
        if skip_replay:
            optional["skip_replay"] = True
        if on_early_view is not None:
            optional["on_early_view"] = on_early_view
        if on_coach_chunk is not None:
            optional["on_coach_chunk"] = on_coach_chunk
        supported = self._handle_text_kwargs
        for key, value in optional.items():
            if supported is None or key in supported:
                kwargs[key] = value
        return await self.chat.handle_text(update_id, user_id, text, today, **kwargs)

    async def _handle_turn(
        self,
        message: Message,
        bot: Bot,
        work_fn: Callable[[EarlyViewCallback, CoachChunkCallback | None], Awaitable[Outcome]],
    ) -> None:
        chat_id, user_id = message.chat.id, message.from_user.id
        stream = CoachStream(bot, chat_id) if self.stream_coach else None
        early_views: list[View] = []
        early_saved = False
        early_reacted_saved = False

        async with status.working(bot, message) as work:
            async def on_early_view(view: View, saved: bool) -> None:
                nonlocal early_saved, early_reacted_saved
                early_views.append(view)
                early_saved = early_saved or saved
                early_deletes: list[int] = []
                await self.messenger.show(
                    bot,
                    chat_id,
                    user_id,
                    Outcome((view,), saved=saved),
                    defer_deletes=early_deletes,
                )
                tasks: list[Awaitable[None]] = [
                    delete_message(bot, chat_id, mid) for mid in early_deletes
                ]
                if saved and not early_reacted_saved:
                    early_reacted_saved = True

                    async def _mark_saved() -> None:
                        await work.wait_seen()
                        await status.finish(bot, message, True)

                    tasks.append(_mark_saved())
                if len(tasks) == 1:
                    await tasks[0]
                elif tasks:
                    await asyncio.gather(*tasks)

            try:
                with span("process"):
                    outcome = await work_fn(
                        on_early_view, stream.on_chunk if stream else None
                    )
            except BaseException:
                if stream is not None and stream.started and stream.message_id is not None:
                    await delete_message(bot, chat_id, stream.message_id)
                raise

        remaining = list(outcome.views)
        for delivered in early_views:
            for idx, view in enumerate(remaining):
                if view == delivered:
                    remaining.pop(idx)
                    break

        streamed_tail: MessageView | None = None
        if (
            stream is not None
            and stream.started
            and remaining
            and isinstance(remaining[-1], MessageView)
            and not remaining[-1].live
        ):
            streamed_tail = remaining.pop()

        deletes: list[int] = []
        if (
            stream is not None
            and stream.started
            and streamed_tail is None
            and stream.message_id is not None
        ):
            deletes.append(stream.message_id)
        if remaining:
            await self.messenger.show(
                bot,
                chat_id,
                user_id,
                Outcome(tuple(remaining), saved=outcome.saved),
                defer_deletes=deletes,
            )
        if streamed_tail is not None:
            with span("stream.finalize"):
                finalized = await stream.finalize(streamed_tail.text)
            if not finalized:
                await self.messenger.show(
                    bot,
                    chat_id,
                    user_id,
                    Outcome((streamed_tail,)),
                    defer_deletes=deletes,
                )

        await self._cleanup(
            bot,
            message,
            deletes,
            early_saved or outcome.saved,
            finish_reaction=not early_reacted_saved,
        )

    async def on_help(self, message: Message, bot: Bot) -> None:
        await self._show(bot, message, await self.chat.help())

    async def _command(self, message: Message, bot: Bot, update: Update, action: UserAction):
        async with status.working(bot, message, typing=False):
            with span("process", action=type(action).__name__):
                outcome = await self.chat.handle_action(
                    update.update_id, message.from_user.id, action, self._day(message),
                    source="command",
                )
        deletes: list[int] = []
        await self.messenger.show(
            bot, message.chat.id, message.from_user.id, outcome, defer_deletes=deletes
        )
        await self._cleanup(bot, message, deletes, outcome.saved)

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
        await self._handle_turn(
            message,
            bot,
            lambda on_early, on_chunk: self._call_handle_text(
                update.update_id,
                message.from_user.id,
                text,
                self._day(message),
                about_me=about_me,
                on_early_view=on_early,
                on_coach_chunk=on_chunk,
            ),
        )

    async def on_voice(self, message: Message, bot: Bot, event_update: Update) -> None:
        update_id, user_id, day = event_update.update_id, message.from_user.id, self._day(message)

        async def run(
            on_early: EarlyViewCallback,
            on_chunk: CoachChunkCallback | None,
        ) -> Outcome:
            # A redelivered update must not download and transcribe the voice again.
            outcome = await self.chat.replay(update_id, user_id, day)
            if outcome is not None:
                return outcome
            try:
                with span("voice", audio_sec=message.voice.duration):
                    text = await self.voice.transcribe(bot, message.voice)
            except VoiceReader.ERRORS as error:
                log.info("voice_failed %s", safe_error(error))
                return await self.chat.fail(update_id, user_id, day, VOICE_FAILED, "voice")
            return await self._call_handle_text(
                update_id,
                user_id,
                text,
                day,
                source="voice",
                transcript=text,
                skip_replay=True,
                on_early_view=on_early,
                on_coach_chunk=on_chunk,
            )

        await self._handle_turn(message, bot, run)

    async def on_button(self, query: CallbackQuery, bot: Bot, event_update: Update) -> None:
        async def _answer() -> None:
            with suppress(TelegramAPIError):
                await query.answer()  # Stop the spinner even if the work below fails.

        answered = asyncio.create_task(_answer())
        chat_id = query.message.chat.id
        try:
            await asyncio.sleep(0)  # Let the answer go out first.
            action = decode(query.data)
            typing = (
                ChatActionSender.typing(
                    bot=bot, chat_id=chat_id, initial_sleep=CHOICE_TYPING_DELAY
                )
                if isinstance(action, ChooseOption) else nullcontext()
            )
            async with typing:
                with span("process", action=type(action).__name__):
                    # A callback has no timestamp, and its message can be old.
                    outcome = await self.chat.handle_action(
                        event_update.update_id, query.from_user.id, action, self._now()
                    )
            await self.messenger.show(
                bot, chat_id, query.from_user.id, outcome, edit=query.message.message_id
            )
        except asyncio.CancelledError:
            if not answered.done():
                answered.cancel()
            with suppress(BaseException):
                await answered
            raise
        finally:
            if not answered.cancelled():
                with suppress(Exception):
                    await answered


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
    annotate(error=type(event.exception).__name__)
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
