import asyncio
import io
import itertools
import logging
import secrets
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import httpx
import pytest
from aiogram import Bot, Dispatcher
from aiogram.client.session.base import BaseSession
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.methods import (
    AnswerCallbackQuery,
    DeleteMessage,
    EditMessageText,
    GetFile,
    SendChatAction,
    SendMessage,
    SendPhoto,
    SetMyCommands,
)
from aiogram.types import Chat, ErrorEvent, File, Message, Update
from PIL import Image

import gym.app as app_module
from gym.application.access import AccessService
from gym.application.heatmap import HeatmapService
from gym.application.ports import CoachReply, HypeError
from gym.application.tracing import LOG_FORMAT, TraceFilter
from gym.application.views import (
    CardView,
    ChooseOption,
    DayItem,
    DaysView,
    EntryView,
    HistoryView,
    ListDays,
    ListExercises,
    OpenDay,
    OpenExercise,
    OpenHistory,
    ProgramView,
    Refresh,
    RenameExercise,
    RepeatLast,
    Undo,
)
from gym.config import Settings
from gym.domain.workout import LoadKind, WorkoutSet
from gym.infrastructure.speech import HttpSpeechToText
from gym.presentation.telegram import build_dispatcher
from gym.presentation.telegram.tracing import TelegramCallTracing
from gym.tracelog import parse, root
from gym.presentation.telegram.callbacks import (
    DayData,
    DaysData,
    ExerciseData,
    HistoryData,
    OptionData,
    RenameData,
    RepeatData,
    ShareData,
    UndoData,
    UndoRenameData,
    decode,
)
from gym.presentation.telegram.handlers import (
    FAILED,
    UNKNOWN_COMMAND,
    UNSUPPORTED,
    VOICE_FAILED,
    on_error,
)
from gym.presentation.telegram import heatmap as heatmap_module
from gym.presentation.telegram.menu import ADMIN_COMMANDS, USER_COMMANDS, publish_commands
from gym.presentation.telegram.messenger import Messenger, safe_error, split
from gym.presentation.telegram.program import ProgramHandlers
from gym.presentation.telegram.share import NOTHING, PREPARING
from gym.presentation.telegram.render import (
    MAX_TEXT,
    card as render_card,
    compact,
    day_button,
    day_card,
    day_label,
    days as render_days,
    history as render_history,
    program as render_program,
    set_line,
)
from conftest import Harness, new_owner, op, s, said


class Wire(BaseSession):
    """Records every Bot API call and answers like Telegram would."""

    def __init__(self):
        super().__init__()
        self.calls = []
        self.message_ids = itertools.count(5000)
        self.voice = b""
        self.edit_error = None

    async def close(self):
        pass

    async def make_request(self, bot, method, timeout=None):
        self.calls.append(method)
        if isinstance(method, SendMessage):
            return Message(
                message_id=next(self.message_ids),
                date=datetime.now(timezone.utc),
                chat=Chat(id=method.chat_id, type="private"),
                text=method.text,
            )
        if isinstance(method, SendPhoto):
            return Message(
                message_id=next(self.message_ids),
                date=datetime.now(timezone.utc),
                chat=Chat(id=method.chat_id, type="private"),
            )
        if isinstance(method, EditMessageText) and self.edit_error:
            raise TelegramBadRequest(method=method, message=self.edit_error)
        if isinstance(method, GetFile):
            return File(file_id=method.file_id, file_unique_id="u", file_path="voice/1.oga")
        return True

    async def stream_content(self, url, **kwargs):
        for start in range(0, len(self.voice), 65536):
            yield self.voice[start: start + 65536]

    def of(self, kind):
        return [call for call in self.calls if isinstance(call, kind)]

    def sent(self):
        return self.of(SendMessage)


class Telegram:
    def __init__(self, uow, ogg):
        self.app = Harness(uow)
        self.owner = self.app.owner
        self.wire = Wire()
        self.wire.voice = ogg
        self.bot = Bot("123456:local-test", session=self.wire)
        self.ids = itertools.count(secrets.randbelow(10**15))
        self.now = datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc)
        self.transcript = "жим 60 на 12"
        self.stt_calls = 0
        self.http = httpx.AsyncClient(transport=httpx.MockTransport(self._stt))
        self.access = AccessService(uow, frozenset({self.owner}))
        self.dp = build_dispatcher(
            chat=self.app.chat,
            access=self.access,
            programs=self.app.programs,
            shares=self.app.shares,
            heatmaps=HeatmapService(uow),
            speech=HttpSpeechToText(self.http, "http://stt/v1", "", "m"),
            zone=ZoneInfo("Europe/Moscow"),
            clock=lambda: self.now,
        )

    def _stt(self, request):
        self.stt_calls += 1
        return httpx.Response(200, json={"text": self.transcript})

    def expect(self, *answers):
        self.app.interpreter.answers.extend(answers)

    async def send(self, text=None, *, data=None, voice=None, owner=None, uid=None, group=False,
                   message_id=None):
        owner = owner or self.owner
        uid = next(self.ids) if uid is None else uid
        user = {"id": owner, "is_bot": False, "first_name": "А"}
        chat = {"id": -100 if group else owner, "type": "group" if group else "private"}
        message = {
            "chat": chat, "from": user, "date": int(self.now.timestamp()),
            "message_id": message_id or 100 + uid % 10**6,
        }
        if data is not None:
            body = {"callback_query": {
                "id": str(uid), "from": user, "chat_instance": "c", "data": data,
                "message": {**message, "from": {"id": 1, "is_bot": True, "first_name": "B"},
                            "text": "card"},
            }}
        elif voice is not None:
            body = {"message": {**message, "voice": {"file_id": "f", "file_unique_id": "u",
                                                     "duration": 3, **voice}}}
        else:
            body = {"message": {**message, "text": text}}
        before = len(self.wire.calls)
        await self.dp.feed_update(self.bot, Update.model_validate({"update_id": uid, **body}))
        return self.wire.calls[before:]

    @staticmethod
    def buttons(method):
        markup = method.reply_markup
        return {b.text: b.callback_data for row in markup.inline_keyboard for b in row} if markup else {}


@pytest.fixture
async def tg(uow, ogg):
    telegram = Telegram(uow, ogg)
    async with telegram.http:
        yield telegram


async def test_a_message_gets_seen_typing_saved_and_one_card(tg):
    tg.expect(said(op("add", "Жим лёжа", s(40, 12, is_warmup=True), s(70, 10, note="тяжело"))))
    calls = await tg.send("жим лёжа разминка 40 на 12, 70 на 10 последний тяжело", message_id=77)
    kinds = [type(c).__name__ for c in calls]
    assert kinds[0] == "SetMessageReaction" and calls[0].reaction[0].emoji == "👀"
    assert calls[0].message_id == 77
    assert "SendChatAction" in kinds and calls[kinds.index("SendChatAction")].action == "typing"
    assert kinds[-1] == "SetMessageReaction" and calls[-1].reaction[0].emoji == "👌"
    (card,) = [c for c in calls if isinstance(c, SendMessage)]
    assert card.parse_mode == "HTML"
    assert "✅ Жим лёжа: +2 подхода" in card.text
    assert "<b>Жим лёжа</b>" in card.text and "1. 40 кг × 12 · разминка" in card.text
    assert "2. 70 кг × 10 · тяжело" in card.text and "Сегодня" in card.text
    assert set(tg.buttons(card)) == {
        "↩️ Отменить", "📖 История", "✏️ Название", "📅 День", "📋 Упражнения",
    }

    await tg.send("/today")
    assert "<b>Жим лёжа</b>\n40×12 · 70×10" in tg.wire.sent()[-1].text
    assert "разминка" not in tg.wire.sent()[-1].text

    calls = await tg.send("ещё 70 на 8")
    (second,) = [c for c in calls if isinstance(c, SendMessage)]
    (deleted,) = [c for c in calls if isinstance(c, DeleteMessage)]
    assert deleted.message_id == 5001, "the previous card is removed from the chat"
    assert "3. 70 кг × 8" in second.text

    tg.expect(said(op("add", "Тяга", s(50, 12))))
    calls = await tg.send("тяга 50 на 12")
    (third,) = [c for c in calls if isinstance(c, SendMessage)]
    assert "🏋️ <b>Тяга</b>" in third.text and "1. 50 кг × 12" in third.text
    assert "Ещё в этот день" not in third.text and "Жим лёжа" not in third.text

    await tg.send("/today")
    today_text = tg.wire.sent()[-1].text
    assert "<b>Жим лёжа</b>" in today_text and "<b>Тяга</b>" in today_text


async def test_buttons_edit_their_message_and_fall_back_to_a_new_card(tg):
    tg.expect(said(op("add", "Жим", s(60, 12))))
    await tg.send("жим 60 на 12")
    card = tg.wire.sent()[-1]
    calls = await tg.send(data=tg.buttons(card)["↩️ Отменить"], message_id=5000)
    assert any(isinstance(c, AnswerCallbackQuery) for c in calls)
    (edit,) = [c for c in calls if isinstance(c, EditMessageText)]
    assert edit.message_id == 5000 and "Отменено добавление в «Жим»" in edit.text
    assert not [c for c in calls if isinstance(c, SendMessage)]

    tg.wire.edit_error = "Bad Request: message can't be edited"
    calls = await tg.send(data=tg.buttons(card)["📋 Упражнения"], message_id=5000)
    (sent,) = [c for c in calls if isinstance(c, SendMessage)]
    (deleted,) = [c for c in calls if isinstance(c, DeleteMessage)]
    assert "Пока нет ни одной записи" in sent.text and deleted.message_id == 5000

    tg.wire.edit_error = "Bad Request: message is not modified"
    calls = await tg.send(data=tg.buttons(card)["📋 Упражнения"], message_id=5001)
    assert not [c for c in calls if isinstance(c, SendMessage)]


async def test_clarifying_question_buttons_and_voice_transcript(tg):
    tg.app.today = date(2026, 3, 10)
    tg.expect(said(op("add", "Жим", s(60, 10)), op("add", "Тяга", s(45, 12))))
    await tg.send("жим и тяга")
    tg.now += timedelta(days=1)
    tg.transcript = "шестьдесят на двенадцать"
    tg.expect(said(op("add", None, s(60, 12))))
    uid = next(tg.ids)
    calls = await tg.send(voice={"file_size": len(tg.wire.voice)}, uid=uid)
    (question,) = [c for c in calls if isinstance(c, SendMessage)]
    assert question.text.startswith("❓ Для какого упражнения?")
    assert "🎙 <i>«шестьдесят на двенадцать»</i>" in question.text
    options = tg.buttons(question)
    assert set(options) == {"Жим", "Тяга", "✖️ Отмена"}
    assert tg.stt_calls == 1 and len(tg.wire.of(GetFile)) == 1

    await tg.send(voice={"file_size": len(tg.wire.voice)}, uid=uid)
    assert tg.stt_calls == 1 and len(tg.wire.of(GetFile)) == 1, "a redelivery is not transcribed"

    calls = await tg.send(data=options["Тяга"], message_id=5001)
    (edit,) = [c for c in calls if isinstance(c, EditMessageText)]
    assert "<b>Тяга</b>" in edit.text and "1. 60 кг × 12" in edit.text


async def test_voice_limits_and_unsupported_input_never_reach_the_model(tg):
    calls = await tg.send(voice={"duration": 120})
    assert [c.text for c in calls if isinstance(c, SendMessage)] == [VOICE_FAILED]
    assert not tg.wire.of(GetFile) and tg.stt_calls == 0
    calls = await tg.send("/frobnicate")
    assert [c.text for c in calls if isinstance(c, SendMessage)] == [UNKNOWN_COMMAND]
    update = {"message": {"chat": {"id": tg.owner, "type": "private"},
                          "from": {"id": tg.owner, "is_bot": False, "first_name": "А"},
                          "date": int(tg.now.timestamp()), "message_id": 9,
                          "sticker": {"file_id": "s", "file_unique_id": "s", "type": "regular",
                                      "width": 1, "height": 1, "is_animated": False,
                                      "is_video": False}}}
    await tg.dp.feed_update(tg.bot, Update.model_validate({"update_id": next(tg.ids), **update}))
    assert tg.wire.sent()[-1].text == UNSUPPORTED
    assert tg.app.interpreter.calls == []


async def test_commands_open_views_and_undo(tg):
    tg.expect(said(op("add", "Жим", s(60, 12))))
    await tg.send("жим")
    await tg.send("/today")
    assert "Сегодня" in tg.wire.sent()[-1].text and "<b>Жим</b>\n60×12" in tg.wire.sent()[-1].text
    await tg.send("/exercises")
    assert "Мои упражнения" in tg.wire.sent()[-1].text
    await tg.send("/undo")
    assert "Отменено добавление" in tg.wire.sent()[-1].text
    await tg.send("/start")
    assert "Арнольд" in tg.wire.sent()[-1].text and "/today" in tg.wire.sent()[-1].text


async def test_yesterday_and_days_list_show_workouts_by_date(tg):
    tg.now -= timedelta(days=1)
    tg.expect(said(op("add", "Жим лёжа", s(60, 12), s(70, 10)),
                   op("add", "Тяга", s(45, 12), note="плечо")))
    await tg.send("жим и тяга")
    tg.now += timedelta(days=1)

    await tg.send("/yesterday")
    card = tg.wire.sent()[-1]
    assert "<b>Вчера · пн, 9 мар</b>\n2 упражнения · 3 подхода" in card.text
    assert "<b>Жим лёжа</b>\n60×12 · 70×10" in card.text and "💬 плечо" in card.text
    buttons = tg.buttons(card)
    assert set(buttons) == {
        "↩️ Отменить", "Жим лёжа", "Тяга", "Сегодня →", "📸 Поделиться", "📅 Тренировки",
        "📋 Упражнения",
    }, "the latest change was made on that day, so it can be undone from there"

    calls = await tg.send(data=buttons["Сегодня →"], message_id=5001)
    (edit,) = [c for c in calls if isinstance(c, EditMessageText)]
    assert "Сегодня · вт, 10 мар" in edit.text and "Записей нет" in edit.text
    assert set(tg.buttons(edit)) == {"← Вчера", "📅 Тренировки", "📋 Упражнения"}

    calls = await tg.send(data=tg.buttons(edit)["📅 Тренировки"], message_id=5001)
    (listed,) = [c for c in calls if isinstance(c, EditMessageText)]
    assert "<b>Вчера · пн, 9 мар</b> · 2 упражнения, 3 подхода\nЖим лёжа, Тяга" in listed.text
    assert set(tg.buttons(listed)) == {"Вчера", "📋 Упражнения"}

    calls = await tg.send(data=tg.buttons(card)["Жим лёжа"], message_id=5001)
    (opened,) = [c for c in calls if isinstance(c, EditMessageText)]
    assert "🏋️ <b>Жим лёжа</b>" in opened.text and "2. 70 кг × 10" in opened.text

    await tg.send("/days")
    assert "Тренировки по дням" in tg.wire.sent()[-1].text
    await tg.send("/history")
    assert "Тренировки по дням" in tg.wire.sent()[-1].text


async def test_coach_answers_stay_in_history_as_plain_text(tg):
    answer = "\n".join(["Совет **номер** " + "а" * 80] * 60)
    tg.app.coach.replies.append(CoachReply(answer))
    tg.expect(said(coach=True))
    calls = await tg.send("как прогрессировать?")
    parts = [c for c in calls if isinstance(c, SendMessage)]
    assert len(parts) == 2 and all(p.parse_mode is None for p in parts)
    assert "".join(p.text for p in parts).replace("\n", "") == answer.replace("\n", "")
    assert calls[-1].reaction == []
    tg.expect(said(op("add", "Жим", s(60, 12))))
    calls = await tg.send("жим")
    assert not [c for c in calls if isinstance(c, DeleteMessage)], "coach answers are kept"


async def test_access_is_closed_until_an_admin_allows(tg):
    stranger = new_owner()
    calls = await tg.send("привет", owner=stranger)
    assert [c.text for c in calls if isinstance(c, SendMessage)] == [
        f"Это закрытый бот. Ваш Telegram ID: {stranger}\n"
        "Отправьте его администратору, чтобы получить доступ."
    ]
    await tg.send(f"/allow {stranger}")
    assert tg.wire.sent()[-1].text == f"Готово: {stranger} может пользоваться ботом."
    await tg.send(f"/allow {stranger}", owner=stranger)
    assert tg.wire.sent()[-1].text == "Эта команда доступна только администратору."
    await tg.send("/users")
    assert str(stranger) in tg.wire.sent()[-1].text
    await tg.send(f"/deny {stranger}")
    assert "закрыт" in tg.wire.sent()[-1].text
    await tg.send("/allow abc")
    assert tg.wire.sent()[-1].text.startswith("Использование: /allow")
    calls = await tg.send("жим", group=True)
    assert calls == []


async def test_old_buttons_and_unexpected_errors_still_answer(tg):
    calls = await tg.send(data="g:20260105:v:1:1", message_id=4000)
    (edit,) = [c for c in calls if isinstance(c, EditMessageText)]
    assert "Эта кнопка устарела" in edit.text
    tg.expect(RuntimeError("boom"))
    await tg.send("жим")
    assert tg.wire.sent()[-1].text == FAILED


async def test_user_text_is_escaped_in_html_cards(tg):
    tg.expect(said(op("add", "<b>Жим</b> & co", s(60, 12, note="<i>"))))
    await tg.send("жим")
    text = tg.wire.sent()[-1].text
    assert "&lt;b&gt;Жим&lt;/b&gt; &amp; co" in text and "· &lt;i&gt;" in text


async def test_command_menu_is_published_for_users_and_admins():
    wire = Wire()
    async with Bot("123456:local-test", session=wire) as bot:
        await publish_commands(bot, frozenset({2, 1}))
    calls = wire.of(SetMyCommands)
    assert calls[0].scope.type == "all_private_chats" and calls[0].commands == USER_COMMANDS
    assert [c.scope.chat_id for c in calls[1:]] == [1, 2]
    assert {c.command for c in ADMIN_COMMANDS} >= {"allow", "deny", "users", "today", "undo"}
    assert [c.command for c in USER_COMMANDS][:3] == ["today", "yesterday", "days"]


def test_exercise_card_hides_other_exercises_of_the_day():
    today = date(2026, 3, 10)
    bench = EntryView(exercise_id=1, exercise="Жим лёжа", date=today, sets=(WorkoutSet(reps=12, kg=60),))
    row = EntryView(exercise_id=2, exercise="Тяга", date=today, sets=(WorkoutSet(reps=10, kg=50),))
    rendered = render_card(CardView(
        date=today, today=today, exercise_id=2, exercise="Тяга", entry=row, others=(bench,),
    ))
    assert "🏋️ <b>Тяга</b>" in rendered.text and "1. 50 кг × 10" in rendered.text
    assert "Ещё в этот день" not in rendered.text and "Жим лёжа" not in rendered.text
    full_day = render_card(CardView(date=today, today=today, others=(bench, row)))
    assert "<b>Жим лёжа</b>" in full_day.text and "<b>Тяга</b>" in full_day.text


def test_formatting_helpers():
    assert set_line(1, WorkoutSet(reps=12, kg=22.5)) == "1. 22,5 кг × 12"
    assert set_line(1, WorkoutSet(reps=12, kg=40, is_warmup=True)) == "1. 40 кг × 12 · разминка"
    assert set_line(
        1, WorkoutSet(reps=12, kg=40, rir=3, note="с паузой", is_warmup=True)
    ) == "1. 40 кг × 12 · разминка · RIR 3 · с паузой"
    assert set_line(2, WorkoutSet(reps=10, kg=20, load=LoadKind.PER_HAND, rir=2)) == (
        "2. 20 кг на руку × 10 · RIR 2"
    )
    assert set_line(3, WorkoutSet(reps=8, load=LoadKind.BODYWEIGHT)) == "3. свой вес × 8"
    assert compact((WorkoutSet(reps=12, kg=60, is_warmup=True), WorkoutSet(reps=10, kg=70))) == (
        "60×12 · 70×10"
    )
    assert compact((WorkoutSet(reps=10, kg=20, load=LoadKind.PER_SIDE),)) == "20×10 (на сторону)"
    assert compact((WorkoutSet(reps=12, load=LoadKind.BODYWEIGHT),) * 2) == "свой вес × 12 · 12"
    assert compact(()) == "только заметка"
    today = date(2026, 3, 10)
    assert day_label(today, today) == "Сегодня · вт, 10 мар"
    assert day_label(date(2026, 3, 9), today) == "Вчера · пн, 9 мар"
    assert day_label(date(2025, 12, 31), today) == "Ср, 31 дек 2025"
    assert [day_button(date(2026, 3, d), today) for d in (10, 9, 2)] == [
        "Сегодня", "Вчера", "Пн, 2 мар"
    ]
    assert split("а" * 10 + "\n" + "б" * 10, 12) == ["а" * 10, "б" * 10]
    assert split("x\n\n", 5) == ["x"]


def test_callback_payloads_round_trip_and_stay_small():
    for data, action in [
        (UndoData(rev=123456789).pack(), Undo(123456789)),
        (ExerciseData(ex=5, day=20260310).pack(), OpenExercise(5, date(2026, 3, 10))),
        (ExerciseData(ex=5).pack(), OpenExercise(5, None)),
        (RepeatData(ex=7).pack(), RepeatLast(7)),
        (HistoryData(ex=7, off=10).pack(), OpenHistory(7, 10)),
        (OptionData(pid="a1b2c3", i=2).pack(), ChooseOption("a1b2c3", 2)),
        ("l:16", ListExercises(16)),
        (DayData(day=20260309).pack(), OpenDay(date(2026, 3, 9))),
        (DayData().pack(), OpenDay(None)),
        (DaysData(off=7).pack(), ListDays(7)),
        (RenameData(ex=7).pack(), RenameExercise(7)),
        (UndoRenameData(id=123456789).pack(), Undo(rename_id=123456789)),
    ]:
        assert decode(data) == action and len(data.encode()) <= 64
    for legacy in ["g:20260105:v:1:1", "", None, "x:abc", "u:1:2:3"]:
        assert decode(legacy) == Refresh()


def test_fit_preserves_markup_and_unescapes_html_entities_on_long_views():
    today = date(2026, 3, 10)
    tricky = '<b>Жим</b> & "тяга" <1>'
    long_note = 'тяжело & "норма" <ok> ' + "а" * 90
    many_sets = tuple(WorkoutSet(reps=10, kg=60 + i, note=long_note) for i in range(45))
    entry = EntryView(exercise_id=1, exercise=tricky, date=today, sets=many_sets)

    rendered_card = render_card(CardView(
        date=today, today=today, exercise_id=1, exercise=tricky, entry=entry, undo_revision=7,
    ))
    assert rendered_card.html is False
    assert len(rendered_card.text) <= MAX_TEXT
    assert rendered_card.markup is not None
    card_buttons = {b.text for row in rendered_card.markup.inline_keyboard for b in row}
    assert {"↩️ Отменить", "📖 История", "✏️ Название", "📅 День", "📋 Упражнения"} <= card_buttons
    rename = next(b for row in rendered_card.markup.inline_keyboard for b in row
                  if b.text == "✏️ Название")
    assert rename.callback_data == RenameData(ex=1).pack()
    renamed = render_card(CardView(date=today, today=today, exercise_id=1, exercise="Жим",
                                   undo_revision=7, undo_rename=3))
    undo = renamed.markup.inline_keyboard[0][0]
    assert undo.text == "↩️ Отменить" and undo.callback_data == UndoRenameData(id=3).pack()
    assert tricky in rendered_card.text
    assert 'тяжело & "норма" <ok>' in rendered_card.text
    for entity in ("&amp;", "&lt;", "&gt;", "&quot;"):
        assert entity not in rendered_card.text
    assert "<b>Сегодня" not in rendered_card.text

    other_entries = tuple(
        EntryView(
            exercise_id=i, exercise=f"{tricky} #{i}", date=today,
            sets=(WorkoutSet(reps=10, kg=50),), session_note=long_note,
        )
        for i in range(1, 35)
    )
    rendered_day = day_card(CardView(date=today, today=today, others=other_entries, undo_revision=7))
    assert rendered_day.html is False and len(rendered_day.text) <= MAX_TEXT
    assert rendered_day.markup is not None
    assert tricky in rendered_day.text and "&amp;" not in rendered_day.text

    rendered_days = render_days(DaysView(
        today=today,
        items=tuple(
            DayItem(date=today - timedelta(days=i), exercises=(f"{tricky} " + "б" * 240,), set_count=3)
            for i in range(25)
        ),
        offset=0, page_size=25, has_more=True,
    ))
    assert rendered_days.html is False and len(rendered_days.text) <= MAX_TEXT
    assert rendered_days.markup is not None
    assert tricky in rendered_days.text and "&amp;" not in rendered_days.text

    rendered_history = render_history(HistoryView(
        today=today, exercise_id=1, exercise=tricky,
        entries=tuple(
            EntryView(exercise_id=1, exercise=tricky, date=today - timedelta(days=i), sets=many_sets[:4])
            for i in range(15)
        ),
        offset=0, page_size=15, has_more=True,
    ))
    assert rendered_history.html is False and len(rendered_history.text) <= MAX_TEXT
    assert rendered_history.markup is not None
    assert tricky in rendered_history.text and "&amp;" not in rendered_history.text

    rendered_program = render_program(ProgramView(
        today=today,
        goal=tricky,
        program_id=1,
        program_date=today,
        notice=f"{tricky} " + "в" * 4050,
    ))
    assert rendered_program.html is False and len(rendered_program.text) <= MAX_TEXT
    assert rendered_program.markup is not None
    assert tricky in rendered_program.text and "&amp;" not in rendered_program.text


async def test_program_handlers_shutdown_cancels_active_tasks_and_logs_safe_errors(caplog):
    started = asyncio.Event()
    cancelled = False

    class BlockingPrograms:
        async def run(self, user_id, program_id, today):
            nonlocal cancelled
            started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled = True
                raise

    handlers = ProgramHandlers(
        BlockingPrograms(), None, None, ZoneInfo("Europe/Moscow"),
        lambda: datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc),
    )
    with caplog.at_level(logging.INFO, logger="gym.presentation.telegram.program"):
        handlers._spawn(handlers._finish(None, 1, 2, 3, date(2026, 3, 10)))
        await started.wait()
        assert len(handlers.tasks) == 1
        await handlers.shutdown()

    assert cancelled is True
    assert not handlers.tasks
    assert not caplog.records, "CancelledError should propagate silently during shutdown"

    class FailingPrograms:
        async def run(self, user_id, program_id, today):
            try:
                raise ValueError("secret inner text")
            except ValueError as cause:
                raise RuntimeError("secret outer user text") from cause

    failing = ProgramHandlers(
        FailingPrograms(), None, None, ZoneInfo("Europe/Moscow"),
        lambda: datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="gym.presentation.telegram.program"):
        failing._spawn(failing._finish(None, 1, 2, 3, date(2026, 3, 10)))
        await failing.wait()

    assert len(caplog.records) == 1
    message = caplog.records[0].getMessage()
    assert "program_task_failed" in message
    assert "error=RuntimeError" in message and "cause=ValueError" in message
    assert "secret" not in message


async def test_safe_error_logging_includes_cause_method_and_status_without_user_text(caplog):
    method = EditMessageText(text="PRIVATE WORKOUT NOTE", chat_id=1, message_id=2)
    try:
        raise TimeoutError("secret token=xyz")
    except TimeoutError as cause:
        api_error = TelegramAPIError(method=method, message="secret api message")
        api_error.status_code = 502
        api_error.__cause__ = cause

    summary = safe_error(api_error)
    assert "error=TelegramAPIError" in summary
    assert "cause=TimeoutError" in summary
    assert "method=editMessageText" in summary
    assert "status_code=502" in summary
    assert "PRIVATE" not in summary and "secret" not in summary

    wire = Wire()
    wire.edit_error = "Bad Request: PRIVATE TEXT"
    async with Bot("123456:local-test", session=wire) as bot:
        with caplog.at_level(logging.INFO, logger="gym.presentation.telegram.messenger"):
            ok = await Messenger(None)._edit(bot, 1, 2, render_card(CardView(
                date=date(2026, 3, 10), today=date(2026, 3, 10),
            )))
        assert ok is False
        edit_log = caplog.records[-1].getMessage()
        assert "edit_failed" in edit_log and "error=TelegramBadRequest" in edit_log
        assert "method=editMessageText" in edit_log and "PRIVATE" not in edit_log

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="gym.presentation.telegram.handlers"):
            await on_error(ErrorEvent(update=Update(update_id=42), exception=api_error), bot)
        err_log = caplog.records[-1].getMessage()
        assert "update_failed update_id=42" in err_log
        assert "cause=TimeoutError" in err_log and "status_code=502" in err_log
        assert "PRIVATE" not in err_log and "secret" not in err_log


def _settings(*, token="123456:local-test", llm_api_key="test-key", admin_ids=frozenset()):
    return Settings(
        telegram_token=token,
        timezone=ZoneInfo("Europe/Moscow"),
        llm_base_url="http://llm/v1",
        llm_api_key=llm_api_key,
        llm_model="test/model",
        stt_base_url="http://stt/v1",
        stt_api_key="",
        stt_model="test/stt",
        admin_ids=admin_ids,
    )


async def test_app_run_allows_empty_admin_ids_and_requires_token_and_llm_key(monkeypatch):
    with pytest.raises(SystemExit):
        await app_module.run(_settings(token="", admin_ids=frozenset({1})))
    with pytest.raises(SystemExit):
        await app_module.run(_settings(llm_api_key="", admin_ids=frozenset({1})))

    disposed = False
    shutdown_called = False
    polled = False

    class FakeEngine:
        async def dispose(self):
            nonlocal disposed
            disposed = True

    wire = Wire()

    class FakeBot(Bot):
        def __init__(self, token: str):
            super().__init__(token, session=wire)

    async def fake_recover(self):
        return None

    async def fake_start_polling(self, bot, **kwargs):
        nonlocal polled, shutdown_called
        polled = True
        original_shutdown = self["program_handlers"].shutdown

        async def wrapped_shutdown():
            nonlocal shutdown_called
            shutdown_called = True
            await original_shutdown()

        self["program_handlers"].shutdown = wrapped_shutdown
        await self.emit_shutdown(bot=bot)

    monkeypatch.setattr(app_module, "create_async_engine", lambda *a, **kw: FakeEngine())
    monkeypatch.setattr(app_module, "async_sessionmaker", lambda *a, **kw: object())
    monkeypatch.setattr(app_module.ProgramService, "recover", fake_recover)
    monkeypatch.setattr(Dispatcher, "start_polling", fake_start_polling)

    await app_module.run(_settings(admin_ids=frozenset()), bot_class=FakeBot)
    assert polled is True
    assert shutdown_called is True
    assert disposed is True
    assert len(wire.of(SetMyCommands)) == 1


async def test_share_button_sends_a_story_photo_and_leaves_the_card_alone(tg):
    tg.now -= timedelta(days=7)
    tg.expect(said(op("add", "Жим лёжа", s(75, 8)), op("add", "Тяга", s(50, 10))))
    await tg.send("жим 75 на 8, тяга 50 на 10")
    tg.now += timedelta(days=7)
    tg.expect(said(op("add", "Жим лёжа", s(40, 12, is_warmup=True), s(80, 8)),
                   op("add", "Тяга", s(50, 10))))
    await tg.send("жим разминка 40 на 12, потом 80 на 8, тяга 50 на 10")

    await tg.send("/today")
    buttons = tg.buttons(tg.wire.sent()[-1])
    assert buttons["📸 Поделиться"] == ShareData(day=20260310).pack()
    assert len(buttons["📸 Поделиться"].encode()) <= 64

    tg.app.hype.phrases.append("Жим 80. Гриф уже боится")
    calls = await tg.send(data=buttons["📸 Поделиться"], message_id=5001)
    (answer,) = [c for c in calls if isinstance(c, AnswerCallbackQuery)]
    assert answer.text == PREPARING
    assert any(isinstance(c, SendChatAction) and c.action == "upload_photo" for c in calls)
    (photo,) = [c for c in calls if isinstance(c, SendPhoto)]
    assert photo.chat_id == tg.owner and photo.caption is None
    picture = Image.open(io.BytesIO(photo.photo.data))
    assert picture.size == (1080, 1920) and photo.photo.filename == "arnold-2026-03-10.jpg"
    assert not [c for c in calls if isinstance(c, (EditMessageText, DeleteMessage, SendMessage))], (
        "the picture is not the live card: the card it was asked from stays as it is"
    )
    (context,) = tg.app.hype.calls
    assert context.training_number == 2
    assert context.totals == {"exercises": 2, "working_sets": 2, "repetitions": 18}
    assert [(r["exercise"], r["kind"], r["kg"], r["previous_kg"]) for r in context.records] == [
        ("Жим лёжа", "weight", 80, 75)
    ], "the warmup is not a record and an equal pull is not one either"
    assert str(tg.owner) not in repr(context)

    tg.app.hype.phrases.append(HypeError("down"))
    calls = await tg.send(data=buttons["📸 Поделиться"], message_id=5001)
    assert [c for c in calls if isinstance(c, SendPhoto)], "a template phrase replaces the model"

    calls = await tg.send(data=ShareData(day=20260301).pack(), message_id=5001)
    assert not [c for c in calls if isinstance(c, SendPhoto)]
    (nothing,) = [c for c in calls if isinstance(c, SendMessage)]
    assert nothing.text == NOTHING
    assert len(tg.app.hype.calls) == 2, "an empty day never reaches the model"


async def test_hitmap_sends_a_png_and_leaves_the_card_alone(tg, monkeypatch):
    calls = await tg.send("/hitmap")
    assert [c.text for c in calls if isinstance(c, SendMessage)] == [heatmap_module.NOTHING]
    assert not [c for c in calls if isinstance(c, SendPhoto)]

    tg.now -= timedelta(days=7)
    tg.expect(said(op("add", "Жим лёжа", s(60, 12))))
    await tg.send("жим 60 на 12")
    tg.now += timedelta(days=7)
    tg.expect(said(op("add", "Жим лёжа", s(65, 8))))
    await tg.send("жим 65 на 8")

    drawn = []
    real_draw = heatmap_module.draw_heatmap
    monkeypatch.setattr(
        heatmap_module, "draw_heatmap", lambda card: drawn.append(card) or real_draw(card)
    )
    for command in ("/hitmap", "/heatmap"):
        calls = await tg.send(command)
        assert any(isinstance(c, SendChatAction) and c.action == "upload_photo" for c in calls)
        (photo,) = [c for c in calls if isinstance(c, SendPhoto)]
        assert photo.chat_id == tg.owner
        assert photo.photo.filename == "arnold-progress-2026-03-10.png"
        assert Image.open(io.BytesIO(photo.photo.data)).format == "PNG"
        assert not [
            c for c in calls if isinstance(c, (EditMessageText, DeleteMessage, SendMessage))
        ]
    assert [(day.date.day, day.level) for day in drawn[0].days] == [(3, 1), (10, 2)]

    def broken(card):
        raise RuntimeError("no font")

    monkeypatch.setattr(heatmap_module, "draw_heatmap", broken)
    calls = await tg.send("/hitmap")
    assert [c.text for c in calls if isinstance(c, SendMessage)] == [heatmap_module.FAILED]


async def test_a_voice_message_leaves_one_complete_trace_without_user_data(tg):
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.addFilter(TraceFilter())
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logger = logging.getLogger("gym")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    tg.bot.session.middleware(TelegramCallTracing())
    try:
        tg.expect(said(op("add", "Жим лёжа", s(60, 12))))
        await tg.send(voice={})
    finally:
        logger.removeHandler(handler)
        logger.setLevel(logging.NOTSET)

    text = stream.getvalue()
    (spans,) = parse(text.splitlines()).values()
    names = {item.name for item in spans}
    assert names >= {
        "update", "user_lock", "access", "process", "voice", "tg.getFile", "tg.download",
        "voice.convert", "voice.stt", "http", "jev", "context", "interpret", "db.tx",
        "db.lock_user", "db.commit", "show", "tg.sendMessage", "tg.setMessageReaction", "cleanup",
    }
    assert {item.status for item in spans} == {"ok"}
    assert "kind=voice" in root(spans).attrs
    assert {item.parent for item in spans} <= {0, *(item.id for item in spans)}
    assert all(" trace=-" not in line for line in text.splitlines())
    assert "жим" not in text.lower() and str(tg.owner) not in text
