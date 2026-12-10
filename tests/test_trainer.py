"""Fitness routing, journal isolation, grounded context and durable coach memory."""

import asyncio
from datetime import date
import itertools
import json
import secrets

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from gym.ai import AIError, AIResponseError
from gym.config import Settings, database_url
from gym.db import Event, Storage
from gym.dialog import DialogService
from gym.domain import DomainService
from gym.trainer import CoachProfile, FitnessAI, TrainerAnswer, TrainerService, TrainerState

D1, D2 = date(2026, 3, 10), date(2026, 3, 11)


class Coach:
    def __init__(self):
        self.intent = "coach"
        self.result = TrainerAnswer(answer="Начнём с цели и доступных дней.")
        self.routes, self.answers = [], []

    async def route(self, text, context):
        self.routes.append((text, context))
        return self.intent

    async def answer(self, text, context):
        self.answers.append((text, context))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class Chat:
    def __init__(self, sessions):
        self.sessions = sessions
        self.owner = 60_000_000_000 + secrets.randbelow(10**10)
        self.ids = itertools.count(secrets.randbelow(10**15))
        self.coach = Coach()
        self.commands = []
        self.journal_calls = []
        self.restart()

    def restart(self):
        self.dialog = DialogService(self.sessions, self.parse)
        self.service = TrainerService(self.dialog, self.coach)

    async def parse(self, text, context):
        self.journal_calls.append((text, context))
        return self.commands.pop(0)

    async def send(self, text, day=D1, uid=None, owner=None):
        return await self.service.handle_input(
            next(self.ids) if uid is None else uid, owner or self.owner, day, text
        )

    async def cards(self):
        async with self.sessions() as session:
            return await DomainService(session).history(self.owner)

    async def state(self):
        async with self.sessions() as session:
            return await session.get(TrainerState, self.owner)


@pytest.fixture
async def chat():
    engine = create_async_engine(database_url())
    try:
        yield Chat(async_sessionmaker(engine, expire_on_commit=False))
    finally:
        await engine.dispose()


def command(reps=10):
    return {
        "action": "append", "station": "Жим", "training_date": None,
        "sets": [{"position": None, "kg": 60, "reps": reps, "load_kind": "kg", "rir": None, "note": None}],
        "session_note": None, "next_time": None, "question": None,
    }


async def test_coach_profile_memory_survives_day_restart_and_update_replay(chat):
    uid = next(chat.ids)
    chat.coach.result = TrainerAnswer(
        answer="План на три дня подготовлен в чате.",
        profile_patch=CoachProfile(goal="Набрать мышцы", days_per_week=3),
    )
    reply = await chat.send("Хочу набрать мышцы, могу 3 дня в неделю", uid=uid)
    assert reply["text"] == chat.coach.result.answer
    assert await chat.cards() == []
    assert chat.journal_calls == []
    state = await chat.state()
    assert state.profile == {"goal": "Набрать мышцы", "days_per_week": 3}
    assert state.version == 1
    chat.restart()
    assert await chat.send("Хочу набрать мышцы, могу 3 дня в неделю", day=D2, uid=uid) == reply
    assert len(chat.coach.routes) == len(chat.coach.answers) == 1
    chat.coach.result = TrainerAnswer(answer="Учту домашние гантели.", profile_patch=CoachProfile(equipment="Гантели"))
    await chat.send("У меня гантели дома", day=D2)
    context = chat.coach.answers[-1][1]
    assert context["profile"] == {"goal": "Набрать мышцы", "days_per_week": 3}
    assert context["conversation"][-1]["content"] == reply["text"]
    assert context["today"] == D2.isoformat()
    assert (await chat.state()).profile == {"goal": "Набрать мышцы", "days_per_week": 3, "equipment": "Гантели"}


async def test_workout_routing_and_coach_grounding_do_not_mutate_journal(chat):
    chat.coach.intent = "journal"
    chat.commands.append(command())
    saved = await chat.send("Жим 60 на 10")
    assert "60 кг × 10" in saved["text"]
    before = await chat.cards()
    chat.coach.intent = "coach"
    chat.coach.result = TrainerAnswer(answer="Пока одна тренировка: для тренда нужно больше дат.")
    await chat.send("Проанализируй мой прогресс")
    context = chat.coach.answers[-1][1]
    assert context["history"][0]["station"] == "Жим"
    assert context["history"][0]["sets"][0]["kg"] == 60
    assert context["metrics"]["totals"]["sets"] == 1
    assert context["history_scope"]["analyzed_records"] == 1
    assert not context["history_scope"]["history_is_complete"]
    assert await chat.cards() == before
    assert len(chat.journal_calls) == 1
    await chat.send("А питание?", owner=chat.owner + 1)
    other_context = chat.coach.answers[-1][1]
    assert other_context["history"] == []
    assert other_context["profile"] == {}
    assert other_context["conversation"] == []


async def test_coach_interrupt_keeps_pending_workout_draft(chat):
    await chat.send("Помоги с питанием")
    chat.coach.intent = "journal"
    chat.commands.append(command(reps=None))
    await chat.send("Жим 60 кг")
    async with chat.sessions() as session:
        before = await Storage(session).get_dialog(chat.owner)
    chat.coach.intent = "coach"
    await chat.send("Как правильно дышать?")
    assert chat.coach.routes[-1][1]["last_activity"] == "journal"
    assert chat.coach.routes[-1][1]["journal"]["draft"]["command"]["sets"][0]["kg"] == 60
    async with chat.sessions() as session:
        assert await Storage(session).get_dialog(chat.owner) == before
    assert await chat.cards() == []


async def test_voice_coaching_keeps_origin_and_latest_conversation_focus(chat):
    uid = next(chat.ids)
    await chat.service.handle_input(uid, chat.owner, D1, "Составь программу", "voice")
    async with chat.sessions() as session:
        event = await session.scalar(select(Event).where(Event.user_id == chat.owner))
        assert event.properties["input_type"] == "voice"
    await chat.send("У меня гантели")
    assert chat.coach.routes[-1][1]["last_activity"] == "coach"


async def test_coach_provider_failure_does_not_change_profile_or_journal(chat):
    await chat.send("Помоги с питанием")
    before = await chat.state()
    chat.coach.result = AIError("provider unavailable")
    reply = await chat.send("Мой вес 80")
    after = await chat.state()
    assert "Не удалось" in reply["text"]
    assert after.profile == before.profile
    assert after.turns == before.turns
    assert after.version == before.version
    assert await chat.cards() == []


async def test_same_update_concurrency_does_not_duplicate_memory(chat):
    uid = next(chat.ids)
    a, b = await asyncio.gather(chat.send("Составь программу", uid=uid), chat.send("Составь программу", uid=uid))
    assert a == b
    assert len(chat.coach.answers) == len(chat.coach.routes) == 1
    assert (await chat.state()).version == 1
    assert len((await chat.state()).turns) == 2


async def test_journal_change_during_analysis_does_not_publish_stale_result(chat):
    started, release = asyncio.Event(), asyncio.Event()

    async def delayed_answer(text, context):
        started.set()
        await release.wait()
        return TrainerAnswer(answer="Неактуальный вывод", profile_patch=CoachProfile(goal="Старая цель"))

    chat.coach.answer = delayed_answer
    task = asyncio.create_task(chat.send("Проанализируй дневник"))
    await started.wait()
    async with chat.sessions() as session, session.begin():
        await DomainService(session).apply(chat.owner, command(), D1)
    release.set()
    result = await task
    assert "изменились" in result["text"]
    assert await chat.state() is None
    assert len(await chat.cards()) == 1


async def test_commands_bypass_routing_and_coach_memory_is_bounded(chat):
    await chat.send("/start")
    await chat.send("/history")
    await chat.send("/cancel")
    assert chat.coach.routes == []
    for number in range(8):
        await chat.send(f"Вопрос тренеру {number}")
    assert len((await chat.state()).turns) == 12
    assert (await chat.state()).turns[0]["content"] == "Вопрос тренеру 2"


async def select_previous_station(chat):
    chat.coach.intent = "journal"
    chat.commands.append(command())
    await chat.send("Жим 60 на 10")
    menu = await chat.send("/history", day=D2)
    data = next(b["data"] for row in menu["buttons"] for b in row if b["text"] == "Жим")
    await chat.service.handle_callback(next(chat.ids), chat.owner, D2, data)


async def unavailable_router(text, context):
    raise AssertionError("deterministic journal action must not call AI router")


@pytest.mark.parametrize("phrase", ["всё как тогда", "все как тогда", "повторить как тогда"])
async def test_exact_repeat_bypasses_ai_router(chat, phrase):
    await select_previous_station(chat)
    chat.coach.route = unavailable_router
    result = await chat.send(phrase, day=D2)
    assert "60 кг × 10" in result["text"]
    assert len(await chat.cards()) == 2
    assert len(chat.journal_calls) == 1
    assert chat.coach.answers == []


@pytest.mark.parametrize("phrase,confirmed", [
    ("да", True), ("да, повторить", True), ("подтверждаю", True),
    ("нет", False), ("отмена", False),
])
async def test_pending_repeat_confirmation_bypasses_ai_router(chat, phrase, confirmed):
    await select_previous_station(chat)
    sparse = command(reps=9)
    sparse["sets"][0].update(position=-1, kg=None, load_kind=None)
    chat.commands.append(sparse)
    question = await chat.send("В последнем девять", day=D2)
    assert "Остальные подходы" in question["text"]
    chat.coach.route = unavailable_router
    result = await chat.send(phrase, day=D2)
    assert len(chat.journal_calls) == 2
    assert chat.coach.answers == []
    cards = await chat.cards()
    if confirmed:
        assert len(cards) == 2 and cards[0]["sets"][0]["reps"] == 9
        assert "60 кг × 9" in result["text"]
    else:
        assert len(cards) == 1
        assert "Повтор отменён" in result["text"]


async def test_plain_yes_outside_repeat_confirmation_stays_with_coach(chat):
    await chat.send("Помоги с питанием")
    await chat.send("да")
    assert len(chat.coach.routes) == len(chat.coach.answers) == 2


async def test_yesterdays_repeat_confirmation_does_not_bypass_router(chat):
    await select_previous_station(chat)
    sparse = command(reps=9)
    sparse["sets"][0].update(position=-1, kg=None, load_kind=None)
    chat.commands.append(sparse)
    await chat.send("В последнем девять", day=D2)
    chat.coach.intent = "coach"
    await chat.send("да", day=date(2026, 3, 12))
    assert chat.coach.routes[-1][0] == "да"
    assert chat.coach.routes[-1][1]["journal"]["draft"] is None
    assert len(chat.coach.answers) == 1
    assert len(await chat.cards()) == 1


async def test_fitness_http_adapter_uses_strict_schemas_and_validates_replies():
    calls = []

    def transport(request):
        body = json.loads(request.content)
        calls.append(body)
        output = {"intent": "coach"} if len(calls) == 1 else {
            "answer": "Нужны рост, возраст и активность.",
            "profile_patch": CoachProfile(weight_kg=80).model_dump(),
        }
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(output)}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http:
        ai = FitnessAI(http, Settings.load())
        assert await ai.route("Мой вес 80 кг", {}) == "coach"
        answer = await ai.answer("Мой вес 80 кг", {})
    assert answer.profile_patch.weight_kg == 80
    assert answer.profile_patch.goal is None
    assert calls[0]["response_format"]["json_schema"]["name"] == "fitness_intent_v1"
    schema = calls[1]["response_format"]["json_schema"]
    assert schema["strict"] is True
    profile_schema = schema["schema"]["$defs"]["CoachProfile"]
    assert set(profile_schema["required"]) == set(profile_schema["properties"])
    assert profile_schema["additionalProperties"] is False


@pytest.mark.parametrize("content,finish_reason", [
    ('{"intent":"delete_workouts"}', "stop"),
    ('{"intent":"coach","unsafe":true}', "stop"),
    ('{"intent":"coach"}', "length"),
    ('not json', "stop"),
])
async def test_bad_route_response_is_not_executed(content, finish_reason):
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={
        "choices": [{"finish_reason": finish_reason, "message": {"content": content}}]
    }))) as http:
        with pytest.raises(AIResponseError):
            await FitnessAI(http, Settings.load()).route("text", {})


@pytest.mark.parametrize("text,expected", [
    ("/start ref42", "Я Арнольд"),
    ("/START@ArnoldGymBot promo", "Я Арнольд"),
    ("/history всё", "Пока нет записей"),
    ("/cancel пожалуйста", "Незавершённый ввод отменён"),
])
async def test_slash_commands_with_arguments_bypass_routing(chat, text, expected):
    # Telegram deep links send "/start <payload>"; arguments never make a command an AI request.
    reply = await chat.send(text)
    assert expected in reply["text"]
    assert chat.coach.routes == [] and chat.journal_calls == []
