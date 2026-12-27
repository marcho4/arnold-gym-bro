import asyncio
import json
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import httpx
import pytest
from aiogram.methods import EditMessageText, SendMessage

from gym.application.ports import CoachReply, ProgramContext, ProgramError
from gym.application.program import (
    ALREADY,
    FAILED,
    NO_GOAL,
    PENDING_TIMEOUT,
    PERIOD,
    STARTED,
    little_data,
)
from gym.application.views import MessageView, Outcome, ProgramView
from gym.infrastructure.llm.client import ChatCompletions
from gym.infrastructure.llm.program import PROGRAM_TIMEOUT, LlmProgramWriter
from conftest import D1, op, s, said
from test_llm import completion, gateway
from test_telegram import Telegram

ZONE = ZoneInfo("Europe/Moscow")
NOW = datetime(2026, 3, 10, 12, 0, tzinfo=ZONE)


async def train(bot, days: int, start=None):
    """One logged bench press on each of ``days`` consecutive dates ending today."""
    start = start or D1 - timedelta(days=days - 1)
    for n in range(days):
        await bot.say("жим", said(op("add", "Жим лёжа", s(60 + n, 10), day=start + timedelta(n))))


async def programs(bot):
    async with bot.uow(read_only=True) as unit:
        latest = await unit.programs.latest(bot.owner)
    return latest


# Service: limits, goal, warning and what the model sees.


def test_little_data_warning_needs_three_weeks_and_six_workouts():
    today = D1
    assert little_data(None, 0, today)
    assert little_data(today - timedelta(days=30), 4, today), "too few workouts"
    assert little_data(today - timedelta(days=10), 8, today), "too short a journal"
    assert little_data(today - timedelta(days=20), 6, today) is None


async def test_a_goal_is_needed_before_a_program(bot):
    view = await bot.programs.overview(bot.owner, NOW, unlimited=False, picking=True)
    assert view.goal is None and not view.picking
    started = await bot.programs.start(bot.owner, 3, NOW, unlimited=False)
    assert started.program_id is None and started.view.notice == NO_GOAL
    assert await programs(bot) is None


async def test_new_users_are_warned_and_can_still_generate(bot):
    await bot.programs.set_goal(bot.owner, "набрать мышечную массу")
    await train(bot, 2)
    view = await bot.programs.overview(bot.owner, NOW, unlimited=False, picking=True)
    assert view.picking and view.goal == "набрать мышечную массу"
    assert "2–3 недели" in view.warning and "тренировок: 2" in view.warning

    await train(bot, 6, start=D1 - timedelta(days=25))
    view = await bot.programs.overview(bot.owner, NOW, unlimited=False)
    assert view.warning is None


async def test_generation_is_saved_and_limited_to_once_in_30_days(bot):
    await bot.programs.set_goal(bot.owner, "сила в жиме")
    await train(bot, 3)
    started = await bot.programs.start(bot.owner, 4, NOW, unlimited=False)
    assert started.program_id and started.view.notice == STARTED and started.view.generating
    again = await bot.programs.start(bot.owner, 4, NOW, unlimited=False)
    assert again.program_id is None and again.view.notice == ALREADY

    bot.writer.texts.append("Сила в жиме · 4 тренировки в неделю · 5 недель\n• День А")
    outcome = await bot.programs.run(bot.owner, started.program_id, D1)
    (message,) = outcome.views
    assert "Программа готова" in message.text and "День А" in message.text
    saved = await programs(bot)
    assert saved.status == "ready" and saved.days_per_week == 4 and saved.goal == "сила в жиме"
    events = [kind for kind, _ in await bot.events() if kind.startswith("program_")]
    assert events == ["program_requested", "program_generated"]

    later = NOW + timedelta(days=29)
    blocked = await bot.programs.start(bot.owner, 3, later, unlimited=False)
    assert blocked.program_id is None
    assert blocked.view.available_on == (NOW + PERIOD).date() and not blocked.view.picking
    assert blocked.view.program_id == saved.id

    admin = await bot.programs.start(bot.owner, 3, later, unlimited=True)
    assert admin.program_id is not None, "admins are not limited"

    shown = await bot.programs.show(bot.owner, later, unlimited=False)
    (text,) = shown.views
    assert isinstance(text, MessageView) and "Цель: сила в жиме" in text.text
    assert "День А" in text.text

    after = await bot.programs.overview(bot.owner, NOW + PERIOD, unlimited=False)
    assert after.available_on is None


async def test_a_failed_generation_does_not_spend_the_attempt(bot):
    await bot.programs.set_goal(bot.owner, "похудеть")
    started = await bot.programs.start(bot.owner, None, NOW, unlimited=False)
    bot.writer.texts.append(ProgramError("gateway"))
    outcome = await bot.programs.run(bot.owner, started.program_id, D1)
    assert outcome.views[0].text == FAILED
    assert (await programs(bot)).status == "failed"

    retry = await bot.programs.start(bot.owner, None, NOW, unlimited=False)
    assert retry.program_id is not None


async def test_a_stuck_generation_expires(bot):
    await bot.programs.set_goal(bot.owner, "выносливость")
    first = await bot.programs.start(bot.owner, 3, NOW, unlimited=False)
    later = NOW + PENDING_TIMEOUT + timedelta(minutes=1)
    view = await bot.programs.overview(bot.owner, later, unlimited=False)
    assert not view.generating
    second = await bot.programs.start(bot.owner, 3, later, unlimited=False)
    assert second.program_id not in (None, first.program_id)
    async with bot.uow(read_only=True) as unit:
        assert (await unit.programs.get(bot.owner, first.program_id)).status == "failed"


async def test_the_model_gets_goal_workouts_and_safe_profile_only(bot):
    async with bot.uow() as unit:
        await unit.lock_user(bot.owner)
        memory = await unit.coach.get(bot.owner)
        memory.profile = {"goal": "масса", "age": 30, "equipment": "зал",
                          "diet_preferences": "без молока", "name": "Иван"}
        await unit.coach.save(bot.owner, memory)
    await train(bot, 3)
    await bot.say("разминка", said(
        op("add", "Жим лёжа", s(40, 15, is_warmup=True), day=D1),
    ))
    started = await bot.programs.start(bot.owner, None, NOW, unlimited=False)
    bot.writer.texts.append("программа")
    await bot.programs.run(bot.owner, started.program_id, D1)
    (context,) = bot.writer.calls
    assert isinstance(context, ProgramContext)
    assert context.goal == "масса" and context.days_per_week is None
    assert context.profile == {
        "age": 30, "equipment": "зал", "diet_preferences": "без молока",
    }, "what /profile shows, without unknown keys"
    assert [w["date"] for w in context.workouts] == ["2026-03-08", "2026-03-09", "2026-03-10"]
    assert context.workouts[0]["sets"] == [
        {"position": 1, "kg": 60, "reps": 10, "load_kind": "kg", "is_warmup": False}
    ]
    assert context.workouts[2]["sets"][1] == {
        "position": 2, "kg": 40, "reps": 15, "load_kind": "kg", "is_warmup": True,
    }
    assert context.metrics["totals"]["training_days"] == 3
    assert context.metrics["totals"]["sets"] == 3
    assert context.metrics["totals"]["warmup_sets"] == 1
    assert context.previous_program is None
    assert str(bot.owner) not in json.dumps(context.__dict__, default=str)


async def test_restart_fails_unfinished_generations(bot):
    await bot.programs.set_goal(bot.owner, "сила")
    started = await bot.programs.start(bot.owner, 3, NOW, unlimited=False)
    await bot.programs.recover()
    async with bot.uow(read_only=True) as unit:
        assert (await unit.programs.get(bot.owner, started.program_id)).status == "failed"
    # The cut-off task then finds nothing to write and reports a failure without duplicating events.
    outcome = await bot.programs.run(bot.owner, started.program_id, D1)
    assert outcome.views[0].text == FAILED and not bot.writer.calls
    events = [kind for kind, _ in await bot.events() if kind.startswith("program_")]
    assert events == ["program_requested"]


async def test_run_returns_empty_outcome_when_closed_before_finish(bot):
    await bot.programs.set_goal(bot.owner, "сила")
    started = await bot.programs.start(bot.owner, 3, NOW, unlimited=False)

    class RacingWriter:
        model = "test/program"

        async def write(self, context: ProgramContext) -> str:
            await bot.programs.recover()
            return "устаревшая программа"

    bot.programs.writer = RacingWriter()
    outcome = await bot.programs.run(bot.owner, started.program_id, D1)
    assert outcome == Outcome(())
    saved = await programs(bot)
    assert saved.status == "failed" and saved.text is None
    events = [kind for kind, _ in await bot.events() if kind.startswith("program_")]
    assert events == ["program_requested"]


async def test_run_catches_unexpected_exception_and_marks_failed(bot):
    await bot.programs.set_goal(bot.owner, "масса")
    started = await bot.programs.start(bot.owner, 3, NOW, unlimited=False)
    bot.writer.texts.append(RuntimeError("unexpected failure"))
    outcome = await bot.programs.run(bot.owner, started.program_id, D1)
    assert outcome.views[0].text == FAILED
    assert (await programs(bot)).status == "failed"
    events = [kind for kind, _ in await bot.events() if kind.startswith("program_")]
    assert events == ["program_requested", "program_failed"]


async def test_run_marks_failed_on_cancelled_error_and_reraises(bot):
    await bot.programs.set_goal(bot.owner, "выносливость")
    started = await bot.programs.start(bot.owner, 3, NOW, unlimited=False)
    entered = asyncio.Event()
    gate = asyncio.Event()

    class HangingWriter:
        model = "test/program"

        async def write(self, context: ProgramContext) -> str:
            entered.set()
            await gate.wait()
            return "never"

    bot.programs.writer = HangingWriter()
    task = asyncio.create_task(bot.programs.run(bot.owner, started.program_id, D1))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert (await programs(bot)).status == "failed"
    events = [kind for kind, _ in await bot.events() if kind.startswith("program_")]
    assert events == ["program_requested", "program_failed"]


async def test_overview_uses_journal_span_ignoring_entries_after_today(bot):
    await bot.programs.set_goal(bot.owner, "масса")
    await train(bot, 6, start=D1 - timedelta(days=25))
    # Looking back at an earlier date sees fewer workouts and warns.
    earlier = NOW - timedelta(days=22)
    view = await bot.programs.overview(bot.owner, earlier, unlimited=False)
    assert view.warning is not None and "тренировок: 4" in view.warning
    # On D1 itself, all 6 workouts spanning >= 21 days clear the warning.
    current = await bot.programs.overview(bot.owner, NOW, unlimited=False)
    assert current.warning is None


# Telegram: the command, the buttons and the background generation.


@pytest.fixture
async def tg(uow, ogg):
    telegram = Telegram(uow, ogg)
    telegram.now = NOW.astimezone(timezone.utc)
    async with telegram.http:
        yield telegram


async def test_program_flow_in_telegram(tg):
    calls = await tg.send("/program")
    (card,) = [c for c in calls if isinstance(c, SendMessage)]
    assert "Цель не указана" in card.text and not tg.buttons(card)

    calls = await tg.send("/program набрать массу")
    (card,) = [c for c in calls if isinstance(c, SendMessage)]
    assert "Цель сохранена" in card.text and "Цель: набрать массу" in card.text
    assert "⚠️ Программа получится точнее" in card.text
    buttons = tg.buttons(card)
    assert {"2", "3", "4", "5", "6", "🤖 На усмотрение тренера", "✖️ Отмена"} == set(buttons)

    tg.app.writer.texts.append("Набор массы · 3 тренировки в неделю · 4 недели")
    calls = await tg.send(data=buttons["3"], message_id=5001)
    (edit,) = [c for c in calls if isinstance(c, EditMessageText)]
    assert "Составляю программу" in edit.text and "⏳" in edit.text
    assert not tg.buttons(edit)

    await tg.dp["program_handlers"].wait()
    ready = tg.wire.sent()[-1]
    assert "Программа готова" in ready.text and "3 тренировки в неделю" in ready.text
    assert tg.app.writer.calls[0].days_per_week == 3

    calls = await tg.send("/program")
    (card,) = [c for c in calls if isinstance(c, SendMessage)]
    assert "Текущая программа — от 10 мар" in card.text
    assert set(tg.buttons(card)) == {"📋 Моя программа", "✨ Новая программа"}, "admin"

    calls = await tg.send(data=tg.buttons(card)["📋 Моя программа"], message_id=5003)
    (shown,) = [c for c in calls if isinstance(c, SendMessage)]
    assert "Цель: набрать массу" in shown.text and "4 недели" in shown.text


async def test_friends_see_when_the_next_program_is_possible(tg):
    friend = tg.owner + 1
    await tg.access.allow(friend, added_by=tg.owner)
    await tg.app.programs.set_goal(friend, "сила")
    started = await tg.app.programs.start(friend, 3, NOW, unlimited=False)
    tg.app.writer.texts.append("программа")
    await tg.app.programs.run(friend, started.program_id, D1)

    calls = await tg.send("/program", owner=friend)
    (card,) = [c for c in calls if isinstance(c, SendMessage)]
    assert "Новую можно составить с 9 апр" in card.text
    assert set(tg.buttons(card)) == {"📋 Моя программа"}


# The model call.


async def test_writer_asks_opus_with_xhigh_effort():
    client, seen = gateway(completion("  Программа  "))
    async with client:
        completions = ChatCompletions(client, "http://x", "k", "anthropic/claude-opus-5.5",
                                      timeout=PROGRAM_TIMEOUT)
        text = await LlmProgramWriter(completions).write(ProgramContext(
            today=D1, goal="масса", days_per_week=None, profile={}, metrics={}, workouts=[],
            workouts_scope={}, previous_program=None,
        ))
    assert text == "Программа"
    body = json.loads(seen[0].content)
    assert body["model"] == "anthropic/claude-opus-5.5"
    assert body["reasoning"] == {"effort": "xhigh"} and body["max_tokens"] == 64000
    assert json.loads(body["messages"][1]["content"])["goal"] == "масса"


@pytest.mark.parametrize("reply", [
    completion("обрыв", finish="length"),
    completion(""),
    httpx.Response(500),
])
async def test_writer_failures_raise_program_error(reply):
    client, _ = gateway(reply, reply)
    async with client:
        writer = LlmProgramWriter(ChatCompletions(client, "http://x", "k", "m"))
        with pytest.raises(ProgramError):
            await writer.write(ProgramContext(
                today=D1, goal="g", days_per_week=3, profile={}, metrics={}, workouts=[],
                workouts_scope={}, previous_program=None,
            ))


async def test_the_coach_sees_only_the_latest_ready_program(bot):
    await bot.say("жим", said(op("add", "Жим лёжа", s(60, 10))))
    bot.coach.replies.append(CoachReply("Программы нет."))
    await bot.say("что по моей программе?", said(coach=True))
    _, context, _ = bot.coach.calls[-1]
    assert context.program is None

    await bot.programs.set_goal(bot.owner, "сила в жиме")
    started = await bot.programs.start(bot.owner, 3, NOW, unlimited=False)
    bot.writer.texts.append("День А: жим 3×5\nДень Б: тяги")
    await bot.programs.run(bot.owner, started.program_id, D1)
    pending = await bot.programs.start(bot.owner, 4, NOW + PERIOD, unlimited=False)
    assert pending.program_id  # a newer pending generation must not hide the ready one

    bot.coach.replies.append(CoachReply("Следующий — день Б."))
    await bot.say("что делать на следующей тренировке по программе?", said(coach=True))
    _, context, _ = bot.coach.calls[-1]
    assert context.program["text"] == "День А: жим 3×5\nДень Б: тяги"
    assert context.program["goal"] == "сила в жиме" and context.program["days_per_week"] == 3
    assert context.program["age_days"] >= 0


async def test_the_coach_dates_the_program_in_the_app_timezone(bot):
    await bot.programs.set_goal(bot.owner, "сила в жиме")
    after_midnight = datetime(2026, 3, 10, 1, 30, tzinfo=ZONE)  # still 9 March in UTC
    started = await bot.programs.start(bot.owner, 3, after_midnight, unlimited=False)
    bot.writer.texts.append("День А: жим 3×5")
    await bot.programs.run(bot.owner, started.program_id, D1)

    bot.coach.replies.append(CoachReply("ok"))
    await bot.say("что по программе?", said(coach=True), day=D1)
    _, context, _ = bot.coach.calls[-1]
    assert context.program["created_on"] == "2026-03-10" and context.program["age_days"] == 0
