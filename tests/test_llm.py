"""LLM gateway and speech adapters against local HTTP fixtures."""

import json
from datetime import date

import httpx
import pytest

from gym.application.commands import (
    Action,
    EntryBrief,
    InterpretContext,
    PendingBrief,
)
from gym.application.ports import (
    CoachContext,
    CoachError,
    HistoryQuery,
    InterpreterError,
    SpeechError,
)
from gym.domain.workout import LoadKind, WorkoutSet
from gym.infrastructure.llm.client import ChatCompletions, retry_delay
from gym.infrastructure.llm.coach import PARTIAL, LlmCoach
from gym.infrastructure.llm.interpreter import SCHEMA, LlmInterpreter
from gym.infrastructure.speech import HttpSpeechToText

TODAY = date(2026, 3, 10)


def completion(content=None, tool_calls=None, finish="stop"):
    message = {"content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": finish}]})


def gateway(*responses):
    """A mock gateway answering in order and recording request bodies."""
    queue, seen = list(responses), []

    def handle(request):
        seen.append(request)
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    return client, seen


def interpretation(**overrides):
    body = {"operations": [], "coach": False, "question": None, "options": []}
    return json.dumps({**body, **overrides}, ensure_ascii=False)


CONTEXT = InterpretContext(
    today=TODAY,
    exercises=("Жим лёжа", "Тяга"),
    focus_exercise="Жим лёжа",
    focus_date=TODAY,
    focus=EntryBrief("Жим лёжа", TODAY, (
        WorkoutSet(reps=12, kg=60), WorkoutSet(reps=8, kg=70, rir=1, note="тяжело"),
    )),
    day_entries=(EntryBrief("Тяга", TODAY, (WorkoutSet(reps=12, load=LoadKind.BODYWEIGHT),)),),
    pending=PendingBrief(("жим 60 на",), "Сколько повторов?"),
)


async def test_interpreter_sends_numbered_focus_and_converts_operations():
    operation = {
        "action": "update", "exercise": None, "date": "2026-03-09",
        "sets": [{"position": -1, "kg": None, "reps": 9, "load": None, "rir": None, "note": " "}],
        "session_note": "", "plan": "75",
    }
    client, seen = gateway(completion(interpretation(operations=[operation], coach=True)))
    async with client:
        result = await LlmInterpreter(ChatCompletions(client, "https://llm.test/v1/", "key", "m")).interpret(
            "в последнем 9", CONTEXT
        )
    request = seen[0]
    assert str(request.url) == "https://llm.test/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer key"
    body = json.loads(request.content)
    assert body["model"] == "m" and body["temperature"] == 0 and body["stream"] is False
    assert body["response_format"]["json_schema"]["strict"] is True
    user = json.loads(body["messages"][1]["content"])
    assert user["message"] == "в последнем 9"
    assert user["context"]["today"] == "2026-03-10 (вторник)"
    assert user["context"]["focus"]["sets"] == [
        {"n": 1, "kg": 60, "reps": 12, "load": "kg"},
        {"n": 2, "kg": 70, "reps": 8, "load": "kg", "rir": 1, "note": "тяжело"},
    ]
    assert user["context"]["day"][0]["sets"][0] == {"n": 1, "kg": None, "reps": 12, "load": "bodyweight"}
    assert user["context"]["pending"] == {"question": "Сколько повторов?", "messages": ["жим 60 на"]}
    (op,) = result.operations
    assert op.action is Action.UPDATE and op.exercise is None and op.date == date(2026, 3, 9)
    assert op.sets[0].position == -1 and op.sets[0].reps == 9 and op.sets[0].note is None
    assert op.session_note is None and op.plan == "75" and result.coach


async def test_a_question_from_the_model_saves_nothing():
    operation = {"action": "add", "exercise": "Жим", "date": None, "sets": [], "session_note": None,
                 "plan": None}
    client, _ = gateway(completion(interpretation(
        operations=[operation], question=" Сколько повторов? ", options=["10", " ", "12", "8", "6", "5"],
    )))
    async with client:
        result = await LlmInterpreter(ChatCompletions(client, "http://x", "", "m")).interpret("жим", CONTEXT)
    assert result.operations == () and result.question == "Сколько повторов?"
    assert result.options == ("10", "12", "8", "6")


async def test_interpreter_knows_recent_training_days_and_can_show_a_day():
    operation = {"action": "day", "exercise": None, "date": "2026-03-06", "sets": [],
                 "session_note": None, "plan": None}
    client, seen = gateway(completion(interpretation(operations=[operation])))
    context = InterpretContext(today=TODAY, training_days=(date(2026, 3, 9), date(2026, 3, 6)))
    async with client:
        result = await LlmInterpreter(ChatCompletions(client, "http://x", "", "m")).interpret(
            "покажи прошлую тренировку", context
        )
    user = json.loads(json.loads(seen[0].content)["messages"][1]["content"])
    assert user["context"]["days"] == ["2026-03-09 (понедельник)", "2026-03-06 (пятница)"]
    (op,) = result.operations
    assert op.action is Action.DAY and op.date == date(2026, 3, 6) and op.exercise is None
    actions = SCHEMA["$defs"]["OperationModel"]["properties"]["action"]["enum"]
    assert "day" in actions


def test_strict_schema_requires_every_key_and_has_no_length_keywords():
    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
            assert "maxLength" not in node and "default" not in node
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(SCHEMA)


@pytest.mark.parametrize(
    "response",
    [
        completion("not json"),
        completion(interpretation(operations=[{"action": "explode"}])),
        completion(interpretation(), finish="length"),
        completion(None),
        httpx.Response(200, json={"choices": [{"message": {"refusal": "no"}}]}),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(400),
        httpx.ReadTimeout("slow"),
        completion(interpretation(operations=[{
            "action": "add", "exercise": "Жим", "date": "вчера", "sets": [], "session_note": None,
            "plan": None,
        }])),
    ],
)
async def test_unusable_responses_raise_interpreter_error(response):
    client, _ = gateway(response)
    async with client:
        with pytest.raises(InterpreterError):
            await LlmInterpreter(ChatCompletions(client, "http://x", "", "m")).interpret("жим", CONTEXT)


async def test_one_bounded_retry_after_a_temporary_failure(monkeypatch):
    delays = []

    async def sleep(seconds):
        delays.append(seconds)

    monkeypatch.setattr("gym.infrastructure.llm.client.asyncio.sleep", sleep)
    client, seen = gateway(
        httpx.Response(429, headers={"Retry-After": "30"}), completion(interpretation(coach=True))
    )
    async with client:
        result = await LlmInterpreter(ChatCompletions(client, "http://x", "", "m")).interpret("?", CONTEXT)
    assert result.coach and len(seen) == 2 and delays == [2.0]
    client, seen = gateway(httpx.Response(503), httpx.Response(503), completion(interpretation()))
    async with client:
        with pytest.raises(InterpreterError):
            await LlmInterpreter(ChatCompletions(client, "http://x", "", "m")).interpret("?", CONTEXT)
    assert len(seen) == 2
    assert retry_delay("nan") == 0.25 and retry_delay(None) == 0.25 and retry_delay("-5") == 0


COACH_CONTEXT = CoachContext(
    today=TODAY, profile={}, conversation=[], history=[], history_scope={}, metrics={},
)


def call(name, arguments, call_id="c1"):
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}


PROFILE_NULLS = {key: None for key in (
    "goal", "age", "height_cm", "weight_kg", "sex", "experience", "days_per_week",
    "session_minutes", "equipment", "limitations", "diet_preferences", "activity_level",
)}


async def test_coach_reads_history_remembers_profile_and_labels_partial_answers():
    client, seen = gateway(
        completion(tool_calls=[call("query_workouts", {
            "start_date": "2026-02-01", "end_date": "2026-03-10", "exercise": "Жим", "offset": 0,
        })], finish="tool_calls"),
        completion(tool_calls=[call("update_profile", {**PROFILE_NULLS, "age": 30, "goal": "сила"},
                                    "c2")], finish="tool_calls"),
        completion("Жим растёт: +5 кг за месяц."),
    )
    queries = []

    async def search(query):
        queries.append(query)
        return {"entries": [{"details_truncated": False}], "has_more": True, "next_offset": 25}

    async with client:
        reply = await LlmCoach(ChatCompletions(client, "http://x", "", "m")).reply(
            "как мой жим? мне 30", COACH_CONTEXT, search
        )
    assert queries == [HistoryQuery(date(2026, 2, 1), TODAY, "Жим", 0)]
    assert reply.profile_updates == {"age": 30, "goal": "сила"}
    assert reply.answer == "Жим растёт: +5 кг за месяц." + PARTIAL
    first = json.loads(seen[0].content)
    assert {tool["function"]["name"] for tool in first["tools"]} == {"query_workouts", "update_profile"}
    assert first["tool_choice"] == "auto"
    last = json.loads(seen[-1].content)["messages"]
    assert [m["role"] for m in last[-4:]] == ["assistant", "tool", "assistant", "tool"]


@pytest.mark.parametrize(
    "responses",
    [
        [completion(tool_calls=[call("drop_tables", {})], finish="tool_calls")],
        [completion(tool_calls=[call("query_workouts", {"start_date": "x"})], finish="tool_calls")],
        [completion("   ")],
        [httpx.Response(500), httpx.Response(500)],
        [completion(tool_calls=[call("update_profile", PROFILE_NULLS, f"c{n}")], finish="tool_calls")
         for n in range(7)],
    ],
)
async def test_coach_failures_raise_coach_error(responses, monkeypatch):
    async def sleep(seconds):
        pass

    monkeypatch.setattr("gym.infrastructure.llm.client.asyncio.sleep", sleep)
    client, _ = gateway(*responses)

    async def search(query):
        raise AssertionError("must not read")

    async with client:
        with pytest.raises(CoachError):
            await LlmCoach(ChatCompletions(client, "http://x", "", "m")).reply("?", COACH_CONTEXT, search)


async def test_speech_converts_ogg_and_uploads_wav(ogg):
    client, seen = gateway(httpx.Response(200, json={"text": " жим 60 на 12 "}))
    async with client:
        text = await HttpSpeechToText(client, "http://stt/v1", "k", "whisper").transcribe(ogg)
    assert text == "жим 60 на 12"
    request = seen[0]
    assert str(request.url) == "http://stt/v1/audio/transcriptions"
    assert b'name="model"' in request.content and b"whisper" in request.content
    assert b"RIFF" in request.content and b"WAVE" in request.content


@pytest.mark.parametrize(
    ("audio", "response"),
    [
        (b"", None),
        (b"x" * (8 * 1024 * 1024 + 1), None),
        (b"not an ogg file", None),
        ("ogg", httpx.Response(200, json={"text": ""})),
        ("ogg", httpx.Response(401)),
    ],
)
async def test_speech_failures_raise_speech_error(ogg, audio, response):
    client, seen = gateway(*([response] if response else []))
    async with client:
        with pytest.raises(SpeechError):
            await HttpSpeechToText(client, "http://stt", "", "m").transcribe(
                ogg if audio == "ogg" else audio
            )
    assert len(seen) == (1 if response else 0)
