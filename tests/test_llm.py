import asyncio
import json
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
from gym.domain.profile import ProfilePatch
from gym.domain.workout import Entry, Exercise, LoadKind, WorkoutSet
from gym.infrastructure.llm.client import ChatCompletions, GatewayError, retry_delay
from gym.infrastructure.llm.coach import MAX_TOOL_CALLS, PARTIAL, LlmCoach
from gym.infrastructure.llm.prompts import COACH_NO_PROGRAM_NOTE, COACH_PROGRAM_NOTE, COACH_PROMPT
from gym.infrastructure.llm.interpreter import SCHEMA, LlmInterpreter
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
        assert body["parallel_tool_calls"] is False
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


async def test_audio_transcribe_offloads_file_io_to_thread(monkeypatch):
    thread_calls = []
    real_to_thread = asyncio.to_thread

    async def spy_to_thread(func, /, *args, **kwargs):
        thread_calls.append(getattr(func, "__name__", repr(func)))
        return await real_to_thread(func, *args, **kwargs)

    async def fake_convert(source, target):
        assert source.read_bytes() == b"fake-ogg-bytes"
        with wave.open(str(target), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SPEECH_RATE)
            wav.writeframes(b"\x00\x00" * 160)

    monkeypatch.setattr("gym.infrastructure.speech.asyncio.to_thread", spy_to_thread)
    monkeypatch.setattr(HttpSpeechToText, "_convert", staticmethod(fake_convert))
    client, seen = gateway(httpx.Response(200, json={"text": "  привет  "}))
    async with client:
        text = await HttpSpeechToText(client, "http://stt/v1", "k", "whisper").transcribe(b"fake-ogg-bytes")
    assert text == "привет"
    assert len(seen) == 1
    assert thread_calls == ["write_bytes", "_read_wav"]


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
        "weight_kg": 80, "notes": [{"text": "болит плечо", "date": "2026-03-01"}],
    })
    result, sent = await interpreted("вешу 82, плечо прошло", context, profile={
        **FACT_NULLS, "weight_kg": 82, "goal": " ", "remove_notes": [1], "clear": ["age"],
        "add_notes": [" ", " не люблю выпады "],
    })
    assert result.profile == ProfilePatch(
        set={"weight_kg": 82}, clear=("age",), add_notes=("не люблю выпады",), forget_notes=(1,),
    )
    assert result.operations == () and not result.coach
    assert sent["profile_open"] is True
    assert sent["profile"]["notes"] == [{"n": 1, "text": "болит плечо", "date": "2026-03-01"}]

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
