import asyncio
import io
import json
import logging
import wave
from contextlib import asynccontextmanager
from datetime import date, timedelta, timezone

import httpx
import pytest

from gym.application.coach import HISTORY_LIMIT, CoachService
from gym.application.commands import (
    Action,
    EntryBrief,
    InterpretContext,
    PendingBrief,
)
from gym.application.ports import (
    CoachContext,
    CoachError,
    CoachMemory,
    CoachReply,
    HistoryQuery,
    InterpreterError,
    ProgramContext,
    SpeechError,
)
from gym.application.routing import MessageIntent
from gym.domain.profile import ProfilePatch
from gym.domain.workout import Entry, Exercise, LoadKind, WorkoutSet
from gym.infrastructure.llm.client import ChatCompletions, GatewayError, retry_delay
from gym.infrastructure.llm.coach import MAX_TOOL_CALLS, PARTIAL, LlmCoach
from gym.infrastructure.llm.prompts import (
    COACH_LIGHT_PROMPT,
    COACH_NO_PROGRAM_NOTE,
    COACH_PROGRAM_NOTE,
    COACH_PROMPT,
    INTERPRETER_PROMPT,
    JOURNAL_ADD_PROMPT,
    JOURNAL_EDIT_PROMPT,
    JOURNAL_RENAME_PROMPT,
    JOURNAL_REPEAT_PROMPT,
    JOURNAL_SHOW_DAY_PROMPT,
    JOURNAL_SHOW_EXERCISE_PROMPT,
    PROFILE_PROMPT,
)
from gym.infrastructure.llm.interpreter import (
    ADD_SCHEMA,
    EDIT_SCHEMA,
    PROFILE_SCHEMA,
    RENAME_SCHEMA,
    REPEAT_SCHEMA,
    SCHEMA,
    SHOW_DAY_SCHEMA,
    SHOW_EXERCISE_SCHEMA,
    LlmInterpreter,
)
from gym.infrastructure.llm.program import MAX_TOKENS as PROGRAM_MAX_TOKENS, LlmProgramWriter
from gym.infrastructure.speech import RATE as SPEECH_RATE, HttpSpeechToText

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
        WorkoutSet(reps=12, kg=60, is_warmup=True),
        WorkoutSet(reps=8, kg=70, rir=1, note="тяжело"),
    )),
    day_entries=(EntryBrief("Тяга", TODAY, (WorkoutSet(reps=12, load=LoadKind.BODYWEIGHT),)),),
    pending=PendingBrief(("жим 60 на",), "Сколько повторов?"),
)


async def test_interpreter_sends_numbered_focus_and_converts_operations():
    operation = {
        "action": "update", "exercise": None, "date": "2026-03-09",
        "sets": [{
            "position": -1, "kg": None, "reps": 9, "load": None,
            "rir": None, "note": " ", "is_warmup": True,
        }],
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
        {"n": 1, "kg": 60, "reps": 12, "load": "kg", "is_warmup": True},
        {"n": 2, "kg": 70, "reps": 8, "load": "kg", "rir": 1, "note": "тяжело"},
    ]
    assert user["context"]["day"][0]["sets"][0] == {"n": 1, "kg": None, "reps": 12, "load": "bodyweight"}
    assert user["context"]["pending"] == {"question": "Сколько повторов?", "messages": ["жим 60 на"]}
    (op,) = result.operations
    assert op.action is Action.UPDATE and op.exercise is None and op.date == date(2026, 3, 9)
    assert op.sets[0].position == -1 and op.sets[0].reps == 9 and op.sets[0].note is None
    assert op.sets[0].is_warmup is True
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


async def test_interpreter_reads_a_rename():
    operation = {"action": "rename", "exercise": None, "date": None, "sets": [],
                 "session_note": None, "plan": None, "new_name": " Жим лёжа "}
    client, seen = gateway(completion(interpretation(operations=[operation])))
    async with client:
        result = await LlmInterpreter(ChatCompletions(client, "http://x", "", "m")).interpret(
            "переименуй в жим лёжа", CONTEXT
        )
    body = json.loads(seen[0].content)
    assert body["response_format"]["json_schema"]["name"] == "gym_message_v6"
    (op,) = result.operations
    assert op.action is Action.RENAME and op.exercise is None and op.new_name == "Жим лёжа"
    properties = SCHEMA["$defs"]["OperationModel"]["properties"]
    assert "rename" in properties["action"]["enum"]
    assert "new_name" in SCHEMA["$defs"]["OperationModel"]["required"]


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
    "session_minutes", "equipment", "diet_preferences", "activity_level",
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
    ("program", "note"),
    [(None, COACH_NO_PROGRAM_NOTE), ({"text": "День А: жим 3×5", "goal": "сила"}, COACH_PROGRAM_NOTE)],
)
async def test_coach_program_goes_into_the_user_message_not_the_system_prompt(program, note):
    client, seen = gateway(completion("ok"))
    context = CoachContext(
        today=TODAY, profile={}, conversation=[], history=[], history_scope={}, metrics={},
        program=program,
    )
    async with client:
        await LlmCoach(ChatCompletions(client, "http://x", "", "m")).reply("что дальше?", context,
                                                                           None)
    system, user = json.loads(seen[0].content)["messages"]
    assert system == {"role": "system", "content": COACH_PROMPT}
    payload = json.loads(user["content"])
    assert payload["program_note"] == note
    assert payload["context"]["program"] == program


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


@pytest.mark.parametrize(
    "error_cls",
    [httpx.ConnectError, httpx.RemoteProtocolError],
)
async def test_transient_connection_and_protocol_errors_retry_once(monkeypatch, error_cls):
    delays = []

    async def sleep(seconds):
        delays.append(seconds)

    monkeypatch.setattr("gym.infrastructure.llm.client.asyncio.sleep", sleep)
    client, seen = gateway(error_cls("secret-internal-detail"), completion(interpretation(coach=True)))
    async with client:
        result = await LlmInterpreter(ChatCompletions(client, "http://x", "", "m")).interpret("?", CONTEXT)
    assert result.coach and len(seen) == 2 and delays == [0.25]

    delays.clear()
    client, seen = gateway(error_cls("secret-body-1"), error_cls("secret-body-2"))
    async with client:
        with pytest.raises(GatewayError) as exc_info:
            await ChatCompletions(client, "http://x", "", "m").create([{"role": "user", "content": "hi"}])
    assert len(seen) == 2 and delays == [0.25]
    assert str(exc_info.value) == "gateway request failed"
    assert "secret-body" not in str(exc_info.value)


async def test_coach_omits_parallel_tool_calls_when_tool_choice_is_none():
    responses = [
        completion(tool_calls=[call("update_profile", PROFILE_NULLS, f"c{n}")], finish="tool_calls")
        for n in range(MAX_TOOL_CALLS)
    ]
    responses.append(completion("Итоговый ответ тренера."))
    client, seen = gateway(*responses)

    async def search(query):
        raise AssertionError("must not read")

    async with client:
        reply = await LlmCoach(ChatCompletions(client, "http://x", "", "m")).reply(
            "?", COACH_CONTEXT, search
        )
    assert reply.answer == "Итоговый ответ тренера."
    assert len(seen) == MAX_TOOL_CALLS + 1
    for req in seen[:-1]:
        body = json.loads(req.content)
        assert body["tool_choice"] == "auto"
        assert body["parallel_tool_calls"] is True
    final_body = json.loads(seen[-1].content)
    assert final_body["tool_choice"] == "none"
    assert "parallel_tool_calls" not in final_body


async def test_program_writer_effort_modes():
    context = ProgramContext(
        today=TODAY, goal="сила", days_per_week=3, profile={}, metrics={}, workouts=[],
        workouts_scope={}, previous_program=None,
    )
    client, seen = gateway(
        completion("  Программа 1  "),
        completion("  Программа 2  "),
        completion("  Программа 3  "),
    )
    async with client:
        completions = ChatCompletions(client, "http://x", "k", "m")
        assert await LlmProgramWriter(completions).write(context) == "Программа 1"
        assert await LlmProgramWriter(completions, effort="medium").write(context) == "Программа 2"
        assert await LlmProgramWriter(completions, effort=None).write(context) == "Программа 3"

    default_body, custom_body, disabled_body = [json.loads(req.content) for req in seen]
    assert default_body["reasoning"] == {"effort": "xhigh"}
    assert default_body["max_tokens"] == PROGRAM_MAX_TOKENS
    assert custom_body["reasoning"] == {"effort": "medium"}
    assert "reasoning" not in disabled_body
    assert disabled_body["max_tokens"] == PROGRAM_MAX_TOKENS


@pytest.mark.parametrize(
    ("total_entries", "expected_complete"),
    [(HISTORY_LIMIT, True), (HISTORY_LIMIT + 1, False)],
)
async def test_coach_service_history_completeness(total_entries, expected_complete):
    requested_limits = []
    exercise = Exercise(id=1, name="Жим лёжа")
    all_entries = [
        Entry(exercise=exercise, date=TODAY - timedelta(days=i), sets=[WorkoutSet(reps=10, kg=60)])
        for i in range(total_entries)
    ]

    class FakeJournal:
        async def history(self, user_id, *, limit, until):
            requested_limits.append(limit)
            return all_entries[:limit]

    class FakeCoachRepo:
        async def get(self, user_id):
            return CoachMemory()

    class FakePrograms:
        async def latest(self, user_id, status=None):
            return None

    class FakeUoW:
        journal = FakeJournal()
        coach = FakeCoachRepo()
        programs = FakePrograms()

    @asynccontextmanager
    async def uow_factory(*, read_only=False):
        yield FakeUoW()

    seen_contexts = []

    class FakeCoach:
        async def reply(self, text, context, search):
            seen_contexts.append(context)
            return CoachReply("ok")

    service = CoachService(uow_factory, FakeCoach(), timezone.utc)
    reply = await service.reply(1, "как дела?", TODAY)
    assert reply.answer == "ok"
    assert requested_limits == [HISTORY_LIMIT + 1]
    (ctx,) = seen_contexts
    assert ctx.history_scope["history_is_complete"] is expected_complete
    assert ctx.history_scope["analyzed_records"] == HISTORY_LIMIT
    assert ctx.history_scope["max_records"] == HISTORY_LIMIT


async def test_audio_transcribe_converts_in_memory_without_disk_io(monkeypatch):
    async def fake_convert(audio: bytes) -> bytes:
        assert audio == b"fake-ogg-bytes"
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SPEECH_RATE)
            wav.writeframes(b"\x00\x00" * 160)
        return buf.getvalue()

    monkeypatch.setattr(HttpSpeechToText, "_convert", staticmethod(fake_convert))
    client, seen = gateway(httpx.Response(200, json={"text": "  привет  "}))
    async with client:
        text = await HttpSpeechToText(client, "http://stt/v1", "k", "whisper").transcribe(b"fake-ogg-bytes")
    assert text == "привет"
    assert len(seen) == 1


FACT_NULLS = {**PROFILE_NULLS, "birth_year": None, "show": False, "add_notes": [],
              "remove_notes": [], "clear": []}


async def interpreted(text, context=CONTEXT, **overrides):
    client, seen = gateway(completion(interpretation(**overrides)))
    async with client:
        result = await LlmInterpreter(ChatCompletions(client, "http://x", "", "m")).interpret(
            text, context
        )
    return result, json.loads(json.loads(seen[0].content)["messages"][1]["content"])["context"]


async def test_interpreter_reads_facts_about_the_user():
    context = InterpretContext(today=TODAY, profile_open=True, profile={
        "weight_kg": 80, "notes": [{"text": "хожу утром", "date": "2026-03-01"}],
    })
    result, sent = await interpreted("вешу 82, теперь хожу вечером", context, profile={
        **FACT_NULLS, "weight_kg": 82, "goal": " ", "remove_notes": [1], "clear": ["age"],
        "add_notes": [" ", " не люблю выпады "],
    })
    assert result.profile == ProfilePatch(
        set={"weight_kg": 82}, clear=("age",), add_notes=("не люблю выпады",), forget_notes=(1,),
    )
    assert result.operations == () and not result.coach
    assert sent["profile_open"] is True
    assert sent["profile"]["notes"] == [{"n": 1, "text": "хожу утром", "date": "2026-03-01"}]

    result, _ = await interpreted("забудь всё", profile={**FACT_NULLS, "clear": ["all"]})
    assert result.profile == ProfilePatch(clear_all=True)
    result, _ = await interpreted("покажи профиль", profile={**FACT_NULLS, "show": True})
    assert result.profile == ProfilePatch(show=True)


async def test_an_object_of_nulls_is_not_a_profile_change():
    result, sent = await interpreted("как растёт жим?", coach=True, profile=FACT_NULLS)
    assert result.profile is None and result.coach
    assert "profile" not in sent and "profile_open" not in sent


async def test_coach_is_told_about_an_impossible_fact_and_still_answers():
    client, seen = gateway(
        completion(tool_calls=[call("update_profile", {**PROFILE_NULLS, "weight_kg": 820})],
                   finish="tool_calls"),
        completion(tool_calls=[call("update_profile", {**PROFILE_NULLS, "note": "сова"}, "c2")],
                   finish="tool_calls"),
        completion("Уточните вес."),
    )
    async with client:
        reply = await LlmCoach(ChatCompletions(client, "http://x", "", "m")).reply(
            "вешу 820", COACH_CONTEXT, None
        )
    assert reply == CoachReply("Уточните вес.", {}, ("сова",))
    first, second = [m for m in json.loads(seen[-1].content)["messages"] if m["role"] == "tool"]
    assert "от 25 до 350 кг" in json.loads(first["content"])["error"]
    assert json.loads(second["content"]) == {"remembered": ["note"]}


# --- ChatCompletions: reasoning effort, safe usage logging, SSE streaming ---


def sse_response(*lines: str, status_code: int = 200, headers: dict[str, str] | None = None):
    body = ("\n".join(lines) + "\n").encode("utf-8")
    merged = {"content-type": "text/event-stream", **(headers or {})}
    return httpx.Response(status_code, content=body, headers=merged)


def sse_data(payload: dict) -> str:
    return "data: " + json.dumps(payload, ensure_ascii=False)


class _FailingMidStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes], error: Exception):
        self._chunks = chunks
        self._error = error

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk
        raise self._error


async def test_completions_reasoning_effort_modes_and_override():
    client, seen = gateway(
        completion("a"),
        completion("b"),
        completion("c"),
        completion("d"),
        completion("e"),
        completion("f"),
        completion("g"),
    )
    msgs = [{"role": "user", "content": "hi"}]
    prog_ctx = ProgramContext(
        today=TODAY, goal="сила", days_per_week=3, profile={}, metrics={}, workouts=[],
        workouts_scope={}, previous_program=None,
    )
    async with client:
        await ChatCompletions(client, "http://x", "k", "m").create(msgs)
        await ChatCompletions(client, "http://x", "k", "m", reasoning_effort="disable").create(msgs)
        await ChatCompletions(client, "http://x", "k", "m", reasoning_effort="low").create(msgs)
        await ChatCompletions(client, "http://x", "k", "m", reasoning_effort="disable").create(
            msgs, reasoning={"effort": "xhigh"}
        )
        await ChatCompletions(client, "http://x", "k", "m", reasoning_effort="low").create(
            msgs, reasoning=None
        )
        await LlmProgramWriter(
            ChatCompletions(client, "http://x", "k", "m", reasoning_effort="disable"),
            effort="xhigh",
        ).write(prog_ctx)
        await LlmProgramWriter(
            ChatCompletions(client, "http://x", "k", "m", reasoning_effort="low"),
            effort=None,
        ).write(prog_ctx)

    bodies = [json.loads(req.content) for req in seen]
    assert "reasoning" not in bodies[0]
    assert bodies[1]["reasoning"] == {"enabled": False}
    assert bodies[2]["reasoning"] == {"effort": "low"}
    assert bodies[3]["reasoning"] == {"effort": "xhigh"}
    assert "reasoning" not in bodies[4]
    assert bodies[5]["reasoning"] == {"effort": "xhigh"}
    assert "reasoning" not in bodies[6]


async def test_completions_logs_usage_safely_without_user_text(caplog):
    openai_resp = httpx.Response(200, json={
        "choices": [{"message": {"content": "ответ"}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 200,
            "completion_tokens": 50,
            "prompt_tokens_details": {"cached_tokens": 120},
            "completion_tokens_details": {"reasoning_tokens": 15},
        },
    })
    deepseek_resp = httpx.Response(200, json={
        "choices": [{"message": {"content": "ответ 2"}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 180,
            "completion_tokens": 40,
            "prompt_cache_hit_tokens": 0,
        },
    })
    client, _ = gateway(openai_resp, deepseek_resp)
    with caplog.at_level(logging.INFO, logger="gym.infrastructure.llm.client"):
        async with client:
            c = ChatCompletions(client, "http://x", "super-secret-api-key", "test/model")
            await c.create([{"role": "user", "content": "личное сообщение пользователя"}])
            await c.create([{"role": "user", "content": "ещё секрет"}])

    logs = [rec.getMessage() for rec in caplog.records if rec.name == "gym.infrastructure.llm.client"]
    assert len(logs) == 2
    assert "llm_call model=test/model" in logs[0]
    assert "prompt_tokens=200 completion_tokens=50 cached_tokens=120 reasoning_tokens=15 stream=False" in logs[0]
    assert "prompt_tokens=180 completion_tokens=40 cached_tokens=0 reasoning_tokens=None stream=False" in logs[1]
    joined = "\n".join(logs)
    assert "личное сообщение" not in joined
    assert "super-secret-api-key" not in joined


async def test_create_stream_emits_text_deltas_ignores_comments_and_logs_usage(caplog):
    stream_resp = sse_response(
        ": OPENROUTER PROCESSING",
        "",
        sse_data({"choices": [{"delta": {"role": "assistant", "content": ""}}]}),
        sse_data({"choices": [{"delta": {"content": "При"}}]}),
        ": keepalive",
        sse_data({"choices": [{"delta": {"content": "вет!"}}]}),
        sse_data({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
        sse_data({
            "choices": [],
            "usage": {
                "prompt_tokens": 90,
                "completion_tokens": 12,
                "prompt_tokens_details": {"cached_tokens": 30},
            },
        }),
        "data: [DONE]",
    )
    client, seen = gateway(stream_resp)
    deltas = []

    async def on_delta(text):
        deltas.append(text)

    with caplog.at_level(logging.INFO, logger="gym.infrastructure.llm.client"):
        async with client:
            choice = await ChatCompletions(
                client, "http://x", "secret-key", "stream/model", reasoning_effort="disable"
            ).create_stream(
                [{"role": "user", "content": "секретный запрос"}],
                on_text_delta=on_delta,
            )

    req_body = json.loads(seen[0].content)
    assert req_body["stream"] is True
    assert req_body["reasoning"] == {"enabled": False}
    assert "stream_options" not in req_body
    assert deltas == ["При", "Привет!"]
    assert choice == {"message": {"content": "Привет!"}, "finish_reason": "stop"}
    logs = [rec.getMessage() for rec in caplog.records if rec.name == "gym.infrastructure.llm.client"]
    assert any(
        "llm_call model=stream/model" in msg
        and "prompt_tokens=90 completion_tokens=12 cached_tokens=30 reasoning_tokens=None stream=True" in msg
        for msg in logs
    )
    assert "секретный запрос" not in "\n".join(logs)


async def test_create_stream_merges_parallel_tool_calls_by_index():
    stream_resp = sse_response(
        sse_data({"choices": [{"delta": {"role": "assistant", "content": ""}}]}),
        sse_data({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "call_a", "type": "function",
             "function": {"name": "query_workouts", "arguments": "{\"start_date\":"}},
        ]}}]}),
        sse_data({"choices": [{"delta": {"tool_calls": [
            {"index": 1, "id": "call_b", "type": "function",
             "function": {"name": "update_profile", "arguments": "{\"age\":"}},
        ]}}]}),
        sse_data({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": "\"2026-03-01\"}"}},
            {"index": 1, "function": {"arguments": "30}"}},
        ]}}]}),
        sse_data({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
        "data: [DONE]",
    )
    client, _ = gateway(stream_resp)
    deltas = []

    async def on_delta(text):
        deltas.append(text)

    async with client:
        choice = await ChatCompletions(client, "http://x", "", "m").create_stream(
            [{"role": "user", "content": "hi"}], on_text_delta=on_delta
        )

    assert deltas == []
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    assert choice["message"]["tool_calls"] == [
        {
            "id": "call_a",
            "type": "function",
            "function": {"name": "query_workouts", "arguments": '{"start_date":"2026-03-01"}'},
        },
        {
            "id": "call_b",
            "type": "function",
            "function": {"name": "update_profile", "arguments": '{"age":30}'},
        },
    ]


@pytest.mark.parametrize(
    "response",
    [
        sse_response(sse_data({"error": {"message": "upstream"}})),
        sse_response(sse_data({"choices": [{"error": "failed"}]})),
        sse_response(sse_data({"choices": [{"delta": {"refusal": "cannot comply"}}]})),
        sse_response("data: {not json}"),
        sse_response(": only comments", "data: [DONE]"),
        httpx.Response(400),
    ],
)
async def test_create_stream_error_and_refusal_chunks_raise_gateway_error(response):
    client, _ = gateway(response)
    async with client:
        with pytest.raises(GatewayError):
            await ChatCompletions(client, "http://x", "", "m").create_stream(
                [{"role": "user", "content": "hi"}]
            )


async def test_create_stream_retries_before_first_chunk_and_not_after(monkeypatch):
    delays = []

    async def sleep(seconds):
        delays.append(seconds)

    monkeypatch.setattr("gym.infrastructure.llm.client.asyncio.sleep", sleep)

    ok_stream = sse_response(
        sse_data({"choices": [{"delta": {"content": "Ок"}, "finish_reason": "stop"}]}),
        "data: [DONE]",
    )
    client, seen = gateway(httpx.Response(429, headers={"Retry-After": "1"}), ok_stream)
    async with client:
        choice = await ChatCompletions(client, "http://x", "", "m").create_stream(
            [{"role": "user", "content": "hi"}]
        )
    assert choice["message"]["content"] == "Ок"
    assert len(seen) == 2 and delays == [1.0]

    delays.clear()
    ok_stream2 = sse_response(
        sse_data({"choices": [{"delta": {"content": "Ок2"}, "finish_reason": "stop"}]}),
        "data: [DONE]",
    )
    client, seen = gateway(httpx.ConnectError("transient"), ok_stream2)
    async with client:
        choice = await ChatCompletions(client, "http://x", "", "m").create_stream(
            [{"role": "user", "content": "hi"}]
        )
    assert choice["message"]["content"] == "Ок2"
    assert len(seen) == 2 and delays == [0.25]

    delays.clear()
    mid_stream = httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=_FailingMidStream(
            [(sse_data({"choices": [{"delta": {"content": "Начало"}}]}) + "\n").encode("utf-8")],
            httpx.RemoteProtocolError("dropped mid-stream"),
        ),
    )
    client, seen = gateway(mid_stream, ok_stream)
    emitted = []

    async def on_delta(text):
        emitted.append(text)

    async with client:
        with pytest.raises(GatewayError) as exc_info:
            await ChatCompletions(client, "http://x", "", "m").create_stream(
                [{"role": "user", "content": "hi"}], on_text_delta=on_delta
            )
    assert emitted == ["Начало"]
    assert len(seen) == 1 and delays == []
    assert str(exc_info.value) == "gateway request failed"


# --- Intent-aware slim LlmInterpreter ---


RICH_CONTEXT = InterpretContext(
    today=TODAY,
    exercises=("Жим лёжа", "Тяга", "Присед"),
    focus_exercise="Жим лёжа",
    focus_date=TODAY,
    focus=EntryBrief("Жим лёжа", TODAY, (WorkoutSet(reps=10, kg=60),)),
    previous=EntryBrief("Жим лёжа", date(2026, 3, 6), (WorkoutSet(reps=10, kg=55),)),
    day_entries=(EntryBrief("Тяга", TODAY, (WorkoutSet(reps=12, load=LoadKind.BODYWEIGHT),)),),
    pending=None,
    coach_reply="Отличный прогресс!",
    training_days=(date(2026, 3, 9), date(2026, 3, 6)),
)


@pytest.mark.parametrize(
    "schema",
    [
        SCHEMA,
        ADD_SCHEMA,
        EDIT_SCHEMA,
        REPEAT_SCHEMA,
        SHOW_DAY_SCHEMA,
        SHOW_EXERCISE_SCHEMA,
        RENAME_SCHEMA,
        PROFILE_SCHEMA,
    ],
)
def test_strict_schema_valid_for_all_interpreter_schemas(schema):
    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
            for forbidden in ("maxLength", "minLength", "default", "title"):
                if not isinstance(node.get(forbidden), dict):
                    assert forbidden not in node
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(schema)


async def test_interpreter_model_selection_precedence():
    client, seen = gateway(
        completion(json.dumps({"date": "2026-03-09", "coach": False, "question": None, "options": []})),
        completion(json.dumps({"operations": [], "coach": False, "question": None, "options": []})),
        completion(interpretation()),
        completion(interpretation()),
        completion(interpretation()),
    )
    async with client:
        default_c = ChatCompletions(client, "http://x", "", "default-model")
        fast_c = ChatCompletions(client, "http://x", "", "fast-model")
        override_c = ChatCompletions(client, "http://x", "", "override-model")
        interp = LlmInterpreter(
            default_c,
            fast_completions=fast_c,
            intent_completions={MessageIntent.JOURNAL_SHOW_DAY: override_c},
        )
        await interp.interpret("вчера", RICH_CONTEXT, intent=MessageIntent.JOURNAL_SHOW_DAY)
        await interp.interpret("жим 60 на 10", RICH_CONTEXT, intent=MessageIntent.JOURNAL_ADD)
        await interp.interpret("10", CONTEXT, intent=MessageIntent.JOURNAL_ADD)
        await interp.interpret("жим 60 на 10, как?", RICH_CONTEXT, intent=MessageIntent.MIXED)
        await interp.interpret("жим 60 на 10", RICH_CONTEXT)

    models = [json.loads(req.content)["model"] for req in seen]
    assert models == [
        "override-model",
        "fast-model",
        "default-model",
        "default-model",
        "default-model",
    ]


async def test_interpreter_slim_add_and_session_note_with_coach_safety_net():
    add_reply = json.dumps({
        "operations": [{
            "exercise": "Жим лёжа",
            "date": None,
            "sets": [
                {"kg": 60, "reps": 10, "load": "kg", "rir": 2, "note": " легко ", "is_warmup": False}
            ],
            "session_note": None,
            "plan": "65 в следующий раз",
        }],
        "coach": True,
        "question": None,
        "options": [],
    }, ensure_ascii=False)
    note_reply = json.dumps({
        "operations": [{
            "exercise": None,
            "date": None,
            "sets": [],
            "session_note": "плечо побаливает",
            "plan": None,
        }],
        "coach": False,
        "question": None,
        "options": [],
    }, ensure_ascii=False)
    client, seen = gateway(completion(add_reply), completion(note_reply))
    async with client:
        fast = ChatCompletions(client, "http://x", "", "fast")
        interp = LlmInterpreter(ChatCompletions(client, "http://x", "", "full"), fast_completions=fast)
        r1 = await interp.interpret(
            "жим 60 на 10 запас 2, пора повышать?", RICH_CONTEXT, intent=MessageIntent.JOURNAL_ADD
        )
        r2 = await interp.interpret(
            "плечо побаливает", RICH_CONTEXT, intent=MessageIntent.JOURNAL_SESSION_NOTE
        )

    body1 = json.loads(seen[0].content)
    assert body1["model"] == "fast"
    assert body1["messages"][0]["content"] == JOURNAL_ADD_PROMPT
    assert body1["response_format"]["json_schema"]["name"] == "gym_add_v1"
    op_props = body1["response_format"]["json_schema"]["schema"]["$defs"]["AddOperationModel"]["properties"]
    set_props = body1["response_format"]["json_schema"]["schema"]["$defs"]["AddSetModel"]["properties"]
    assert "action" not in op_props and "new_name" not in op_props and "position" not in set_props
    ctx1 = json.loads(body1["messages"][1]["content"])["context"]
    assert set(ctx1) == {"today", "exercises", "focus"}

    (op1,) = r1.operations
    assert op1.action is Action.ADD and op1.exercise == "Жим лёжа"
    assert op1.sets[0].position is None and op1.sets[0].kg == 60 and op1.sets[0].reps == 10
    assert op1.sets[0].rir == 2 and op1.sets[0].note == "легко" and op1.sets[0].is_warmup is False
    assert op1.plan == "65 в следующий раз"
    assert r1.coach is True

    (op2,) = r2.operations
    assert op2.action is Action.ADD and op2.exercise is None and op2.sets == ()
    assert op2.session_note == "плечо побаливает" and r2.coach is False


async def test_interpreter_slim_edit_update_and_delete():
    upd = json.dumps({
        "operations": [{
            "action": "update", "exercise": None, "date": None,
            "sets": [{
                "position": -1, "kg": None, "reps": 9, "load": None,
                "rir": None, "note": None, "is_warmup": None,
            }],
            "session_note": None, "plan": None,
        }],
        "coach": False, "question": None, "options": [],
    })
    dele = json.dumps({
        "operations": [{
            "action": "delete", "exercise": "Тяга", "date": None,
            "sets": [], "session_note": None, "plan": None,
        }],
        "coach": False, "question": None, "options": [],
    })
    client, seen = gateway(completion(upd), completion(dele))
    async with client:
        interp = LlmInterpreter(ChatCompletions(client, "http://x", "", "m"))
        r_upd = await interp.interpret("в последнем 9", RICH_CONTEXT, intent=MessageIntent.JOURNAL_UPDATE)
        r_del = await interp.interpret("удали тягу", RICH_CONTEXT, intent=MessageIntent.JOURNAL_DELETE)

    body = json.loads(seen[0].content)
    assert body["messages"][0]["content"] == JOURNAL_EDIT_PROMPT
    assert body["response_format"]["json_schema"]["name"] == "gym_edit_v1"
    op_props = body["response_format"]["json_schema"]["schema"]["$defs"]["EditOperationModel"]["properties"]
    assert op_props["action"]["enum"] == ["update", "delete", "add"]
    assert "new_name" not in op_props
    ctx = json.loads(body["messages"][1]["content"])["context"]
    assert set(ctx) == {"today", "exercises", "focus", "day"}

    assert r_upd.operations[0].action is Action.UPDATE and r_upd.operations[0].sets[0].position == -1
    assert r_upd.operations[0].sets[0].reps == 9
    assert r_del.operations[0].action is Action.DELETE and r_del.operations[0].exercise == "Тяга"


async def test_interpreter_slim_repeat():
    rep = json.dumps({
        "exercise": None,
        "date": None,
        "sets": [{
            "position": -1, "kg": None, "reps": 9, "load": None,
            "rir": None, "note": None, "is_warmup": None,
        }],
        "coach": False, "question": None, "options": [],
    })
    client, seen = gateway(completion(rep))
    async with client:
        interp = LlmInterpreter(ChatCompletions(client, "http://x", "", "m"))
        res = await interp.interpret(
            "как в прошлый раз, но в последнем 9", RICH_CONTEXT, intent=MessageIntent.JOURNAL_REPEAT
        )

    body = json.loads(seen[0].content)
    assert body["messages"][0]["content"] == JOURNAL_REPEAT_PROMPT
    assert body["response_format"]["json_schema"]["name"] == "gym_repeat_v1"
    ctx = json.loads(body["messages"][1]["content"])["context"]
    assert set(ctx) == {"today", "exercises", "focus", "previous"}
    (op,) = res.operations
    assert op.action is Action.REPEAT and op.exercise is None and op.sets[0].position == -1
    assert op.sets[0].reps == 9


async def test_interpreter_slim_show_day():
    reply = json.dumps({"date": "2026-03-06", "coach": False, "question": None, "options": []})
    client, seen = gateway(completion(reply))
    async with client:
        interp = LlmInterpreter(ChatCompletions(client, "http://x", "", "m"))
        res = await interp.interpret(
            "покажи прошлую тренировку", RICH_CONTEXT, intent=MessageIntent.JOURNAL_SHOW_DAY
        )

    body = json.loads(seen[0].content)
    assert body["messages"][0]["content"] == JOURNAL_SHOW_DAY_PROMPT
    assert body["response_format"]["json_schema"]["name"] == "gym_show_day_v1"
    ctx = json.loads(body["messages"][1]["content"])["context"]
    assert set(ctx) == {"today", "days"}
    assert "exercises" not in ctx
    (op,) = res.operations
    assert op.action is Action.DAY and op.exercise is None and op.date == date(2026, 3, 6)


async def test_interpreter_slim_show_exercise():
    reply = json.dumps({
        "exercise": "Тяга", "date": "2026-03-09", "coach": False, "question": None, "options": [],
    }, ensure_ascii=False)
    client, seen = gateway(completion(reply))
    async with client:
        interp = LlmInterpreter(ChatCompletions(client, "http://x", "", "m"))
        res = await interp.interpret(
            "что делал на тяге вчера", RICH_CONTEXT, intent=MessageIntent.JOURNAL_SHOW_EXERCISE
        )

    body = json.loads(seen[0].content)
    assert body["messages"][0]["content"] == JOURNAL_SHOW_EXERCISE_PROMPT
    assert body["response_format"]["json_schema"]["name"] == "gym_show_exercise_v1"
    ctx = json.loads(body["messages"][1]["content"])["context"]
    assert set(ctx) == {"today", "exercises", "focus_exercise"}
    assert ctx["focus_exercise"] == "Жим лёжа"
    (op,) = res.operations
    assert op.action is Action.SHOW and op.exercise == "Тяга" and op.date == date(2026, 3, 9)


async def test_interpreter_slim_rename_with_and_without_pending():
    r1_json = json.dumps(
        {"exercise": None, "new_name": "Жим на наклонной", "question": None, "options": []},
        ensure_ascii=False,
    )
    r2_json = json.dumps(
        {"exercise": "Жим лежак", "new_name": "Жим лёжа", "question": None, "options": []},
        ensure_ascii=False,
    )
    rename_pending_ctx = InterpretContext(
        today=TODAY,
        exercises=("Жим лежак", "Жим лёжа"),
        focus_exercise="Жим лежак",
        focus_date=TODAY,
        pending=PendingBrief((), "Как назвать «Жим лежак»?"),
    )
    client, seen = gateway(completion(r1_json), completion(r2_json))
    async with client:
        default_c = ChatCompletions(client, "http://x", "", "default")
        fast_c = ChatCompletions(client, "http://x", "", "fast")
        interp = LlmInterpreter(default_c, fast_completions=fast_c)
        res1 = await interp.interpret(
            "переименуй в жим на наклонной", RICH_CONTEXT, intent=MessageIntent.JOURNAL_RENAME
        )
        res2 = await interp.interpret(
            "жим лёжа", rename_pending_ctx, intent=MessageIntent.JOURNAL_RENAME
        )

    body1, body2 = [json.loads(req.content) for req in seen]
    assert body1["model"] == "fast"
    assert body1["messages"][0]["content"] == JOURNAL_RENAME_PROMPT
    assert body1["response_format"]["json_schema"]["name"] == "gym_rename_v1"
    ctx1 = json.loads(body1["messages"][1]["content"])["context"]
    assert set(ctx1) == {"exercises", "focus_exercise"}
    assert res1.operations[0].action is Action.RENAME and res1.operations[0].new_name == "Жим на наклонной"

    assert body2["model"] == "default"
    assert body2["messages"][0]["content"] == JOURNAL_RENAME_PROMPT
    assert body2["response_format"]["json_schema"]["name"] == "gym_rename_v1"
    ctx2 = json.loads(body2["messages"][1]["content"])["context"]
    assert set(ctx2) == {"exercises", "focus_exercise", "pending"}
    assert res2.operations[0].action is Action.RENAME
    assert res2.operations[0].exercise == "Жим лежак" and res2.operations[0].new_name == "Жим лёжа"


async def test_interpreter_slim_profile_uses_fast_model_and_minimal_context():
    reply = json.dumps({
        "profile": {**FACT_NULLS, "weight_kg": 82.0, "height_cm": 180},
        "coach": False, "question": None, "options": [],
    }, ensure_ascii=False)
    profile_ctx = InterpretContext(
        today=TODAY,
        exercises=("Жим лёжа",),
        profile={"goal": "масса"},
        profile_open=True,
    )
    client, seen = gateway(completion(reply))
    async with client:
        interp = LlmInterpreter(
            ChatCompletions(client, "http://x", "", "full"),
            fast_completions=ChatCompletions(client, "http://x", "", "fast"),
        )
        res = await interp.interpret("вешу 82, рост 180", profile_ctx, intent=MessageIntent.COACH_PROFILE)

    body = json.loads(seen[0].content)
    assert body["model"] == "fast"
    assert body["messages"][0]["content"] == PROFILE_PROMPT
    assert body["response_format"]["json_schema"]["name"] == "gym_profile_v1"
    ctx = json.loads(body["messages"][1]["content"])["context"]
    assert set(ctx) == {"today", "profile", "profile_open"}
    assert res.profile == ProfilePatch(set={"weight_kg": 82.0, "height_cm": 180})
    assert res.operations == () and res.coach is False


async def test_interpreter_profile_with_focus_and_closed_card_uses_full_schema_for_disambiguation():
    client, seen = gateway(completion(interpretation(
        question="Это вес тела или вес в подходе?",
        options=["вес тела", "вес в последнем подходе"],
    )))
    mid_workout = InterpretContext(
        today=TODAY,
        exercises=("Жим лёжа",),
        focus_exercise="Жим лёжа",
        focus_date=TODAY,
        profile={},
        profile_open=False,
    )
    async with client:
        interp = LlmInterpreter(
            ChatCompletions(client, "http://x", "", "full"),
            fast_completions=ChatCompletions(client, "http://x", "", "fast"),
        )
        res = await interp.interpret("вес 82", mid_workout, intent=MessageIntent.COACH_PROFILE)

    body = json.loads(seen[0].content)
    assert body["messages"][0]["content"] == INTERPRETER_PROMPT
    assert body["response_format"]["json_schema"]["name"] == "gym_message_v6"
    assert res.question == "Это вес тела или вес в подходе?"


async def test_interpreter_falls_back_to_full_prompt_on_mixed_unclear_and_pending():
    client, seen = gateway(
        completion(interpretation()),
        completion(interpretation()),
        completion(interpretation()),
    )
    async with client:
        interp = LlmInterpreter(
            ChatCompletions(client, "http://x", "", "full"),
            fast_completions=ChatCompletions(client, "http://x", "", "fast"),
        )
        await interp.interpret("жим 60 на 10, нормально?", RICH_CONTEXT, intent=MessageIntent.MIXED)
        await interp.interpret("эээ", RICH_CONTEXT, intent=MessageIntent.UNCLEAR)
        await interp.interpret("10", CONTEXT, intent=MessageIntent.JOURNAL_ADD)

    for req in seen:
        body = json.loads(req.content)
        assert body["model"] == "full"
        assert body["messages"][0]["content"] == INTERPRETER_PROMPT
        assert body["response_format"]["json_schema"]["name"] == "gym_message_v6"


async def test_interpreter_slim_question_saves_nothing_and_invalid_date_raises():
    q_reply = json.dumps({
        "date": "2026-03-09", "coach": False,
        "question": " За какой день? ", "options": ["Вчера", " ", "Позавчера", "3", "4", "5"],
    }, ensure_ascii=False)
    bad_date = json.dumps({"date": "вчера", "coach": False, "question": None, "options": []})
    client, _ = gateway(completion(q_reply), completion(bad_date))
    async with client:
        interp = LlmInterpreter(ChatCompletions(client, "http://x", "", "m"))
        asked = await interp.interpret("покажи", RICH_CONTEXT, intent=MessageIntent.JOURNAL_SHOW_DAY)
        assert asked.operations == () and asked.question == "За какой день?"
        assert asked.options == ("Вчера", "Позавчера", "3", "4")
        with pytest.raises(InterpreterError):
            await interp.interpret("вчера", RICH_CONTEXT, intent=MessageIntent.JOURNAL_SHOW_DAY)


# --- Intent-aware, parallel-tool, streaming LlmCoach ---


async def test_coach_model_selection_and_tool_scoping_by_intent():
    client, seen = gateway(
        completion("Привет!"),
        completion("Запомнил."),
        completion("Держи спину ровно."),
        completion("Ешь 1.6 г белка на кг."),
        completion("Прогресс отличный!"),
        completion("Специальный ответ."),
    )
    rich_coach_ctx = CoachContext(
        today=TODAY,
        profile={"goal": "сила"},
        conversation=[{"role": "user", "content": "привет"}],
        history=[{"exercise": "Жим лёжа", "date": "2026-03-09"}],
        history_scope={"max_records": 100},
        metrics={"totals": {"sets": 10}},
        program={"text": "День А"},
    )
    empty_coach_ctx = COACH_CONTEXT
    async with client:
        coach = LlmCoach(
            ChatCompletions(client, "http://x", "", "default-coach"),
            fast_completions=ChatCompletions(client, "http://x", "", "fast-coach"),
            intent_completions={
                MessageIntent.COACH_RECOVERY: ChatCompletions(client, "http://x", "", "recovery-coach")
            },
        )
        await coach.reply("привет", rich_coach_ctx, None, intent=MessageIntent.COACH_GENERAL)
        await coach.reply("я вешу 80", rich_coach_ctx, None, intent=MessageIntent.COACH_PROFILE)
        await coach.reply("техника тяги", empty_coach_ctx, None, intent=MessageIntent.COACH_TECHNIQUE)
        await coach.reply("сколько белка", rich_coach_ctx, None, intent=MessageIntent.COACH_NUTRITION)
        await coach.reply("как прогресс?", rich_coach_ctx, None, intent=MessageIntent.COACH_PROGRESS)
        await coach.reply("болит плечо", rich_coach_ctx, None, intent=MessageIntent.COACH_RECOVERY)

    bodies = [json.loads(req.content) for req in seen]

    assert bodies[0]["model"] == "fast-coach"
    assert bodies[0]["messages"][0]["content"] == COACH_LIGHT_PROMPT
    assert "tools" not in bodies[0] and "tool_choice" not in bodies[0]
    assert "parallel_tool_calls" not in bodies[0]
    user0 = json.loads(bodies[0]["messages"][1]["content"])
    assert "program_note" not in user0
    assert set(user0["context"]) == {"today", "profile", "conversation"}

    assert bodies[1]["model"] == "fast-coach"
    assert bodies[1]["messages"][0]["content"] == COACH_LIGHT_PROMPT
    assert [t["function"]["name"] for t in bodies[1]["tools"]] == ["update_profile"]
    user1 = json.loads(bodies[1]["messages"][1]["content"])
    assert "program_note" not in user1
    assert set(user1["context"]) == {"today", "profile", "conversation"}

    assert bodies[2]["model"] == "fast-coach"
    assert bodies[2]["messages"][0]["content"] == COACH_PROMPT
    assert [t["function"]["name"] for t in bodies[2]["tools"]] == ["update_profile"]
    user2 = json.loads(bodies[2]["messages"][1]["content"])
    assert "history" not in user2["context"] and "program" not in user2["context"]
    assert "program_note" not in user2

    assert bodies[3]["model"] == "fast-coach"
    assert [t["function"]["name"] for t in bodies[3]["tools"]] == ["update_profile"]
    user3 = json.loads(bodies[3]["messages"][1]["content"])
    assert user3["context"]["history"] and user3["context"]["program"] == {"text": "День А"}
    assert user3["program_note"] == COACH_PROGRAM_NOTE

    assert bodies[4]["model"] == "default-coach"
    assert bodies[4]["messages"][0]["content"] == COACH_PROMPT
    assert {t["function"]["name"] for t in bodies[4]["tools"]} == {"query_workouts", "update_profile"}

    assert bodies[5]["model"] == "recovery-coach"
    assert {t["function"]["name"] for t in bodies[5]["tools"]} == {"query_workouts", "update_profile"}


async def test_coach_rejects_disallowed_tool_for_scoped_intent():
    client, _ = gateway(
        completion(tool_calls=[call("query_workouts", {
            "start_date": "2026-02-01", "end_date": "2026-03-10", "exercise": None, "offset": 0,
        })], finish="tool_calls"),
        completion(tool_calls=[call("update_profile", PROFILE_NULLS)], finish="tool_calls"),
    )

    async def search(query):
        raise AssertionError("must not read")

    async with client:
        coach = LlmCoach(ChatCompletions(client, "http://x", "", "m"))
        with pytest.raises(CoachError):
            await coach.reply("я вешу 80", COACH_CONTEXT, search, intent=MessageIntent.COACH_PROFILE)
        with pytest.raises(CoachError):
            await coach.reply("привет", COACH_CONTEXT, search, intent=MessageIntent.COACH_GENERAL)


async def test_coach_executes_parallel_query_workouts_concurrently():
    client, seen = gateway(
        completion(
            tool_calls=[
                call("query_workouts", {
                    "start_date": "2026-02-01", "end_date": "2026-02-28", "exercise": "Жим лёжа", "offset": 0,
                }, "c1"),
                call("update_profile", {**PROFILE_NULLS, "weight_kg": 82.0}, "c2"),
                call("query_workouts", {
                    "start_date": "2026-03-01", "end_date": "2026-03-10", "exercise": "Тяга", "offset": 0,
                }, "c3"),
            ],
            finish="tool_calls",
        ),
        completion("Оба упражнения растут."),
    )

    entered = 0
    both_entered = asyncio.Event()

    async def search(query: HistoryQuery):
        nonlocal entered
        entered += 1
        if entered == 2:
            both_entered.set()
        await asyncio.wait_for(both_entered.wait(), timeout=1.0)
        return {"entries": [{"exercise": query.exercise}], "has_more": False}

    async with client:
        reply = await LlmCoach(ChatCompletions(client, "http://x", "", "m")).reply(
            "сравни жим и тягу, я вешу 82", COACH_CONTEXT, search, intent=MessageIntent.COACH_PROGRESS
        )

    assert reply.answer == "Оба упражнения растут."
    assert reply.profile_updates == {"weight_kg": 82.0}
    second_msgs = json.loads(seen[1].content)["messages"]
    tool_msgs = [m for m in second_msgs if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["c1", "c2", "c3"]
    assert json.loads(tool_msgs[0]["content"])["entries"][0]["exercise"] == "Жим лёжа"
    assert json.loads(tool_msgs[1]["content"]) == {"remembered": ["weight_kg"]}
    assert json.loads(tool_msgs[2]["content"])["entries"][0]["exercise"] == "Тяга"


async def test_coach_streaming_with_tool_call_and_partial_suffix():
    tool_stream = sse_response(
        sse_data({"choices": [{"delta": {"role": "assistant", "content": ""}}]}),
        sse_data({"choices": [{"delta": {"tool_calls": [{
            "index": 0, "id": "call_1", "type": "function",
            "function": {
                "name": "query_workouts",
                "arguments": json.dumps({
                    "start_date": "2026-02-01", "end_date": "2026-03-10",
                    "exercise": "Жим лёжа", "offset": 0,
                }, ensure_ascii=False),
            },
        }]}}]}),
        sse_data({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
        "data: [DONE]",
    )
    answer_stream = sse_response(
        sse_data({"choices": [{"delta": {"content": "Жим "}}]}),
        sse_data({"choices": [{"delta": {"content": "растёт!"}}]}),
        sse_data({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
        "data: [DONE]",
    )
    client, seen = gateway(tool_stream, answer_stream)
    chunks = []

    async def on_chunk(text: str):
        chunks.append(text)

    async def search(query: HistoryQuery):
        return {"entries": [{"details_truncated": False}], "has_more": True, "next_offset": 25}

    async with client:
        reply = await LlmCoach(ChatCompletions(client, "http://x", "", "m")).reply(
            "как жим?", COACH_CONTEXT, search, intent=MessageIntent.COACH_PROGRESS, on_chunk=on_chunk
        )

    assert all(json.loads(req.content)["stream"] is True for req in seen)
    assert chunks == ["Жим ", "Жим растёт!"]
    assert reply.answer == "Жим растёт!" + PARTIAL
