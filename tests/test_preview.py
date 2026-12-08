"""The offline preview exercises the real persistence and service boundaries."""

import pytest
from aiohttp.test_utils import TestClient, TestServer
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from gym.config import database_url
from gym.dialog import DialogService
from gym.preview import FixtureCoach, create_app, fixture_parse
from gym.trainer import TrainerService


@pytest.fixture
async def demo():
    engine = create_async_engine(database_url())
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    service = TrainerService(DialogService(sessions, fixture_parse), FixtureCoach())
    async with TestClient(TestServer(create_app(sessions, service))) as client:
        yield client
    await engine.dispose()


async def send(client, **body):
    response = await client.post("/api/message", json=body)
    assert response.status == 200
    return await response.json()


def button(state, label):
    return next(button["data"] for row in state["messages"][-1]["buttons"]
                for button in row if button["text"] == label)


async def test_demo_records_edits_undoes_and_coaches_without_mutating_journal(demo):
    initial = await (await demo.get("/api/state")).json()
    assert not initial["cards"]
    saved = await send(demo, text="Жим у окна 60 на 12, 70 на 8")
    assert [item["reps"] for item in saved["cards"][0]["sets"]] == [12, 8]
    saved = await send(demo, text="70 на 7")
    assert len(saved["cards"][0]["sets"]) == 3
    await send(demo, data=button(saved, "Исправить"))
    edited = await send(demo, text="В последнем восемь")
    assert edited["cards"][0]["sets"][-1]["reps"] == 8
    restored = await send(demo, data=button(edited, "Отменить последнее изменение"))
    assert restored["cards"][0]["sets"][-1]["reps"] == 7
    for prompt in ("Проанализируй мои тренировки", "Составь план на 3 дня", "Помоги с питанием"):
        coached = await send(demo, text=prompt)
        assert coached["cards"] == restored["cards"]
        assert len(coached["messages"][-1]["text"]) > 80
    analyzed = await send(demo, text="Проанализируй мои тренировки")
    assert "Подходов: 3" in analyzed["messages"][-1]["text"]
    reset = await (await demo.post("/api/reset", json={})).json()
    assert not reset["cards"]


async def test_demo_clarifies_incomplete_sets_and_can_repeat_yesterday(demo):
    await demo.get("/api/state")
    draft = await send(demo, text="70 кг")
    assert not draft["cards"]
    await send(demo, text="8 повторов")
    saved = await send(demo, text="Жим у окна")
    assert saved["cards"][0]["sets"][0]["kg"] == 70
    await demo.post("/api/reset", json={})
    yesterday = await send(demo, text="Вчера тяга сидя 45 на 12")
    assert yesterday["cards"][0]["date"] < yesterday["today"]
    menu = await send(demo, text="/history")
    view = await send(demo, data=button(menu, "Тяга сидя"))
    repeated = await send(demo, data=button(view, "Повторить как тогда"))
    assert len(repeated["cards"]) == 2
    assert repeated["cards"][0]["date"] == repeated["today"]


@pytest.mark.parametrize("body", [{}, {"text": ""}, {"text": 5}, {"data": "x" * 65},
                                 {"text": "x", "data": "y"}, ["hi"]])
async def test_demo_rejects_malformed_messages(demo, body):
    response = await demo.post("/api/message", json=body)
    assert response.status == 400
