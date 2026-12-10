import json
import secrets
from datetime import date
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from gym.ai import AI, AIResponseError, WorkoutMessage
from gym.analytics import HistoryQuery, MAX_QUERIES, PAGE_SIZE, WorkoutReader
from gym.config import database_url
from gym.db import EntryRevision, Storage
from gym.dialog import DialogService
from gym.domain import DomainService

DAY = date(2026, 3, 10)
ARGS = dict(start_date="2026-03-01", end_date="2026-03-10", station=None, offset=0)
ANALYZE = dict(action="analyze", training_date=None, station=None, sets=[],
               session_note=None, next_time=None, question=None)


def query(**changes):
    return HistoryQuery.model_validate_json(json.dumps(ARGS | changes))


def tool_call(arguments=None, name="query_workouts"):
    return {"finish_reason": "tool_calls", "message": {
        "content": None, "tool_calls": [{
            "id": "call_history", "type": "function", "function": {
                "name": name, "arguments": json.dumps(ARGS if arguments is None else arguments),
            },
        }],
    }}


def final(content="Результаты за 1–10 марта: 1 тренировочный день."):
    return {"finish_reason": "stop", "message": {"content": content}}


@pytest.fixture
def settings():
    return SimpleNamespace(llm_base_url="https://llm.test/v1", llm_api_key="secret", llm_model="test")


@pytest.fixture
async def sessions():
    engine = create_async_engine(database_url())
    try:
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


@pytest.fixture
def owner():
    return secrets.randbelow(10**14) + 10**12


async def save(sessions, owner, day=DAY, **changes):
    command = dict(action="append", station="Жим", sets=[
        dict(kg=60, reps=10, load_kind="kg", rir=2, note="медленно")
    ], session_note="Ощущения", next_time="65 на 8") | changes
    async with sessions() as session, session.begin():
        return await DomainService(session).apply(owner, command, day)


async def test_reader_owner_dates_station_deleted_and_read_only(sessions, owner):
    await save(sessions, owner)
    await save(sessions, owner + 1, station="Чужое упражнение")
    await save(sessions, owner, day=date(2026, 2, 28))
    deleted = await save(sessions, owner, station="Тяга")
    async with sessions() as session, session.begin():
        await DomainService(session).undo(owner, "Тяга", DAY, deleted["revision"])

    reader = WorkoutReader(sessions, owner, DAY)
    result = await reader.query(query())
    assert len(result["entries"]) == 1
    entry = result["entries"][0]
    assert entry["station"] == "Жим"
    assert entry["sets"][0]["rir"] == 2
    assert entry["session_note"] == "Ощущения"
    assert entry["next_time"] == "65 на 8"
    assert not result["has_more"]
    assert await reader.query(query(station="жим' OR 1=1 --")) == {
        "start_date": "2026-03-01", "end_date": "2026-03-10",
        "station": "жим' OR 1=1 --", "entries": [], "has_more": False, "next_offset": None,
    }
    assert (await reader.query(query(station="  ЖИМ  ")))["entries"] == result["entries"]
    assert "error" in await reader.query(query(end_date="2026-03-11"))

    # Inspect the actual PostgreSQL transaction used for the SELECT.
    class CheckedSession:
        async def __aenter__(self):
            self.session = sessions()
            await self.session.__aenter__()
            return self

        async def __aexit__(self, *args):
            return await self.session.__aexit__(*args)

        def begin(self):
            return self.session.begin()

        async def execute(self, statement):
            if not isinstance(statement, type(text(""))):
                assert (await self.session.execute(text("SHOW transaction_read_only"))).scalar() == "on"
                assert (await self.session.execute(text("SHOW statement_timeout"))).scalar() == "3s"
            return await self.session.execute(statement)

    assert (await WorkoutReader(CheckedSession, owner, DAY).query(query()))["entries"] == result["entries"]


async def test_reader_paginates_and_marks_clipped_details(sessions, owner):
    for i in range(PAGE_SIZE + 1):
        await save(sessions, owner, station=f"Станция {i}", session_note="я" * 500)
    reader = WorkoutReader(sessions, owner, DAY)
    first = await reader.query(query())
    assert first["has_more"]
    second = await reader.query(query(offset=first["next_offset"]))
    assert not second["has_more"]
    assert len(first["entries"]) + len(second["entries"]) == PAGE_SIZE + 1
    assert first["entries"][0]["details_truncated"]
    assert len(first["entries"][0]["session_note"]) == 200


@pytest.mark.parametrize("changes", [
    {"user_id": 1}, {"sql": "DELETE FROM entries"}, {"offset": -1}, {"offset": True},
    {"offset": 10001}, {"end_date": "2026-02-28"}, {"start_date": "2020-01-01"},
])
def test_query_rejects_untrusted_arguments(changes):
    with pytest.raises(ValidationError):
        query(**changes)


def test_analysis_cannot_be_batched_with_mutation():
    with pytest.raises(ValidationError):
        WorkoutMessage.model_validate({"commands": [ANALYZE, ANALYZE | {"action": "append"}]})


async def test_analysis_tool_protocol_and_budget(settings):
    calls, reads = [], []

    def transport(request):
        body = json.loads(request.content)
        calls.append(body)
        if len(calls) <= MAX_QUERIES:
            return httpx.Response(200, json={"choices": [tool_call()]})
        assert body["tool_choice"] == "none"
        return httpx.Response(200, json={"choices": [final()]})

    async def read(arguments):
        reads.append(arguments)
        return {"entries": [], "has_more": False}

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        answer = await AI(client, settings).analyze("Суммируй месяц", {"message_date": DAY.isoformat()}, read)
    assert answer.startswith("Результаты")
    assert len(reads) == MAX_QUERIES
    assert calls[0]["tool_choice"] == "required"
    assert calls[1]["messages"][-1]["role"] == "tool"
    assert calls[1]["messages"][-1]["tool_call_id"] == "call_history"
    assert "user_id" not in calls[0]["tools"][0]["function"]["parameters"]["properties"]


@pytest.mark.parametrize("response", [
    final("Invented without reading"), tool_call(name="execute_sql"),
    tool_call(ARGS | {"user_id": 42}), tool_call(ARGS | {"sql": "SELECT * FROM users"}),
    {"finish_reason": "length", "message": {"tool_calls": tool_call()["message"]["tool_calls"]}},
    {"finish_reason": "tool_calls", "message": {"tool_calls": [
        *tool_call()["message"]["tool_calls"], *tool_call()["message"]["tool_calls"],
    ]}},
])
async def test_analysis_rejects_bad_calls_before_reading(settings, response):
    async def read(arguments):
        pytest.fail("must reject before database access")

    async with httpx.AsyncClient(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"choices": [response]})
    )) as client:
        with pytest.raises(AIResponseError):
            await AI(client, settings).analyze("тест", {}, read)


@pytest.mark.parametrize("result", [
    {"entries": [], "has_more": True, "next_offset": 25},
    {"entries": [{"details_truncated": True}], "has_more": False},
])
async def test_partial_analysis_is_labelled_by_application(settings, result):
    count = 0

    def transport(request):
        nonlocal count
        count += 1
        return httpx.Response(200, json={"choices": [tool_call() if count == 1 else final()]})

    async def read(arguments):
        return result

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        assert "Анализ частичный" in await AI(client, settings).analyze("тест", {}, read)


async def test_dialog_analysis_is_read_only_preserves_draft_and_replays(sessions, owner, settings):
    saved = await save(sessions, owner)
    async with sessions() as session, session.begin():
        await Storage(session).save_dialog(owner, DAY, {"draft": {"kind": "missing", "command": {}}})
    requests = []

    def transport(request):
        body = json.loads(request.content)
        requests.append(body)
        if "response_format" in body:
            return httpx.Response(200, json={"choices": [final(json.dumps({"commands": [ANALYZE]}))]})
        if body["messages"][-1]["role"] == "user":
            return httpx.Response(200, json={"choices": [tool_call()]})
        result = json.loads(body["messages"][-1]["content"])
        assert result["entries"][0]["sets"][0]["kg"] == 60
        return httpx.Response(200, json={"choices": [final()]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        service = DialogService(sessions, AI(client, settings))
        uid = secrets.randbelow(10**15)
        reply = await service.handle_input(uid, owner, DAY, "Суммируй месяц")
        assert reply["text"].startswith("Результаты")
        assert await service.handle_input(uid, owner, DAY, "Суммируй месяц") == reply
    assert len(requests) == 3
    async with sessions() as session:
        assert (await Storage(session).get_dialog(owner))["state"]["draft"]
        assert (await DomainService(session).get_entry(owner, saved["id"]))["revision"] == 1
        revisions = (await session.execute(select(EntryRevision).where(EntryRevision.user_id == owner))).scalars().all()
        assert len(revisions) == 1
