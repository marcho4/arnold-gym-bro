import asyncio
import json
import wave
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError

from gym.ai import (
    AI,
    AIError,
    AIResponseError,
    MAX_VOICE_BYTES,
    VoiceError,
    WorkoutCommand,
    WorkoutMessage,
)


def command(**changes):
    result = {
        "action": "append",
        "training_date": None,
        "station": "жим",
        "sets": [
            {
                "position": None,
                "kg": 50.5,
                "reps": 10,
                "load_kind": "kg",
                "rir": 2,
                "note": None,
            }
        ],
        "session_note": None,
        "next_time": None,
        "question": None,
    }
    result.update(changes)
    return result


def completion(value=None, **changes):
    result = {
        "finish_reason": "stop",
        "message": {"content": json.dumps({"commands": [command() if value is None else value]})},
    }
    result.update(changes)
    return {"choices": [result]}


@pytest.fixture
def settings():
    return SimpleNamespace(
        llm_base_url="https://llm.test/api/v1/",
        llm_api_key="llm-secret",
        llm_model="test/command",
        stt_base_url="https://stt.test/v1/",
        stt_api_key="stt-secret",
        stt_model="test/transcribe",
        ffmpeg_bin="ffmpeg",
    )


def write_wav(path, duration=0.1):
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\0\0" * int(duration * 16000))


@pytest.mark.asyncio
async def test_parse_wire_contract_and_model_schema(settings):
    context = {"edit_mode": False, "history": [{"note": "контекст"}]}

    def handle(request):
        assert str(request.url) == "https://llm.test/api/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer llm-secret"
        assert request.headers["Content-Type"] == "application/json"
        assert request.extensions["timeout"] == {
            "connect": 10,
            "read": 45,
            "write": 30,
            "pool": 10,
        }
        body = json.loads(request.content)
        assert body["model"] == "test/command"
        assert body["stream"] is False
        assert [m["role"] for m in body["messages"]] == ["system", "user"]
        assert json.loads(body["messages"][1]["content"]) == {
            "text": "жим 50,5 на 10",
            "context": context,
        }
        assert body["response_format"] == {
            "type": "json_schema",
            "json_schema": {
                "name": "workout_message_v2",
                "strict": True,
                "schema": WorkoutMessage.model_json_schema(),
            },
        }
        return httpx.Response(200, json=completion())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        result = await AI(client, settings).parse("жим 50,5 на 10", context)
    assert result.commands[0].sets[0].kg == 50.5


def test_schema_requires_every_key_and_forbids_extras():
    schema = WorkoutMessage.model_json_schema()
    for model_schema in [schema, *schema["$defs"].values()]:
        assert model_schema["additionalProperties"] is False
        assert set(model_schema["required"]) == set(model_schema["properties"])


@pytest.mark.parametrize(
    "field,value",
    [
        ("position", 0),
        ("position", -2),
        ("position", -1.0),
        ("position", True),
        ("position", "2"),
        ("kg", 0),
        ("kg", -1),
        ("kg", float("inf")),
        ("kg", float("nan")),
        ("kg", True),
        ("kg", "50"),
        ("reps", 0),
        ("reps", -1),
        ("reps", 1.5),
        ("reps", True),
        ("rir", -1),
        ("rir", 11),
        ("rir", "2"),
        ("rir", True),
        ("load_kind", "plates"),
        ("note", 3),
        ("unexpected", "field"),
    ],
)
def test_invalid_set_fields_fail_closed(field, value):
    data = command()
    data["sets"][0][field] = value
    with pytest.raises(ValidationError):
        WorkoutCommand.model_validate(data)


@pytest.mark.parametrize("position", [-1, 1, 100, None])
def test_valid_positions_and_nullable_set_fields(position):
    data = command(sets=[dict.fromkeys(command()["sets"][0])])
    data["sets"][0]["position"] = position
    assert WorkoutCommand.model_validate(data).sets[0].position == position


@pytest.mark.parametrize(
    "data",
    [
        {key: value for key, value in command().items() if key != "question"},
        command(extra="forbidden"),
        command(action="delete"),
        command(sets=None),
        command(sets=[{"kg": 50, "reps": 10}]),
        command(station=123),
    ],
)
def test_invalid_command_fields(data):
    with pytest.raises(ValidationError):
        WorkoutCommand.model_validate(data)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"choices": []},
        {"choices": None},
        {"choices": [{}]},
        {"choices": [None]},
        {"choices": {"message": {}}},
        completion(finish_reason="length"),
        completion(finish_reason="content_filter"),
        completion(message={"refusal": "refused", "content": json.dumps(command())}),
        completion(message={"content": ""}),
        completion(message={"content": None}),
        completion(message={"content": [{"text": "bad"}]}),
        completion(message={"content": "```json\n{}\n```"}),
        completion(command(action="unknown")),
        completion(command(extra="bad")),
    ],
)
async def test_rejects_bad_provider_command_payloads(settings, payload):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    ) as client:
        with pytest.raises(AIResponseError):
            await AI(client, settings).parse("тест", {})


@pytest.mark.asyncio
async def test_malformed_provider_json(settings):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, text="not json"))
    ) as client:
        with pytest.raises(AIResponseError):
            await AI(client, settings).parse("тест", {})


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [429, 500, 503, 599])
async def test_one_bounded_retry_after_temporary_status(settings, monkeypatch, status):
    calls = []
    delays = []

    async def sleep(seconds):
        delays.append(seconds)

    monkeypatch.setattr("gym.ai.asyncio.sleep", sleep)

    def handle(request):
        calls.append(request)
        return (
            httpx.Response(status, headers={"Retry-After": "99999"})
            if len(calls) == 1
            else httpx.Response(200, json=completion())
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        await AI(client, settings).parse("тест", {})
    assert len(calls) == 2
    assert delays == [2.0]


@pytest.mark.asyncio
@pytest.mark.parametrize("status,expected_calls", [(400, 1), (401, 1), (429, 2), (503, 2)])
async def test_errors_have_no_unbounded_retry(settings, monkeypatch, status, expected_calls):
    calls = []

    async def sleep(seconds):
        pass

    monkeypatch.setattr("gym.ai.asyncio.sleep", sleep)

    def handle(request):
        calls.append(request)
        return httpx.Response(status, text="secret upstream details")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(AIError) as error:
            await AI(client, settings).parse("тест", {})
    assert len(calls) == expected_calls
    assert "secret" not in str(error.value)


@pytest.mark.asyncio
async def test_network_timeout_is_safe_error(settings):
    def handle(request):
        raise httpx.ReadTimeout("secret", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(AIError, match="request failed"):
            await AI(client, settings).parse("тест", {})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload", [{"text": "  жим пятьдесят на десять  "}, {}, {"text": "  "}, {"text": 123}]
)
async def test_stt_multipart_and_cleanup(settings, monkeypatch, payload):
    paths = []

    async def convert(source, target):
        paths.append(source.parent)
        assert source.read_bytes() == b"OGG voice bytes"
        write_wav(target)

    def handle(request):
        assert str(request.url) == "https://stt.test/v1/audio/transcriptions"
        assert request.headers["Authorization"] == "Bearer stt-secret"
        assert request.headers["Content-Type"].startswith("multipart/form-data; boundary=")
        body = request.content
        for field, value in [
            ("model", "test/transcribe"),
            ("language", "ru"),
            ("response_format", "json"),
        ]:
            assert f'name="{field}"\r\n\r\n{value}'.encode() in body
        assert b'name="file"; filename="voice.wav"' in body
        assert b"Content-Type: audio/wav" in body
        assert b"RIFF" in body and b"WAVE" in body
        return httpx.Response(200, json=payload)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        ai = AI(client, settings)
        monkeypatch.setattr(ai, "_convert", convert)
        if payload.get("text") == "  жим пятьдесят на десять  ":
            assert await ai.transcribe(b"OGG voice bytes") == "жим пятьдесят на десять"
        else:
            with pytest.raises(VoiceError):
                await ai.transcribe(b"OGG voice bytes")
    assert paths and all(not path.exists() for path in paths)


@pytest.mark.asyncio
async def test_stt_retry_reuploads_complete_wav_once(settings, monkeypatch):
    calls = []
    paths = []

    async def convert(source, target):
        paths.append(source.parent)
        write_wav(target)

    async def sleep(seconds):
        assert 0 <= seconds <= 2

    def handle(request):
        calls.append(request)
        assert b"RIFF" in request.content and b"WAVE" in request.content
        return httpx.Response(503) if len(calls) == 1 else httpx.Response(200, json={"text": "жим"})

    monkeypatch.setattr("gym.ai.asyncio.sleep", sleep)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        ai = AI(client, settings)
        monkeypatch.setattr(ai, "_convert", convert)
        assert await ai.transcribe(b"voice") == "жим"
    assert len(calls) == 2 and len(paths) == 1
    assert not paths[0].exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("audio", [b"", b"x" * (MAX_VOICE_BYTES + 1)])
async def test_voice_input_bounds_before_conversion(settings, monkeypatch, audio):
    async with httpx.AsyncClient() as client:
        ai = AI(client, settings)

        async def convert(*args):
            pytest.fail("must reject before invoking FFmpeg")

        monkeypatch.setattr(ai, "_convert", convert)
        with pytest.raises(VoiceError):
            await ai.transcribe(audio)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["too_long", "bad_wav", "ffmpeg", "http"])
async def test_voice_error_paths_always_clean_temp_files(settings, monkeypatch, failure):
    paths = []

    async def convert(source, target):
        paths.append(source.parent)
        if failure == "ffmpeg":
            raise VoiceError("decode failed")
        if failure == "bad_wav":
            target.write_bytes(b"not a WAV")
        else:
            write_wav(target, 90.01 if failure == "too_long" else 0.1)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(400))
    ) as client:
        ai = AI(client, settings)
        monkeypatch.setattr(ai, "_convert", convert)
        with pytest.raises(VoiceError):
            await ai.transcribe(b"voice")
    assert paths and all(not path.exists() for path in paths)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["timeout", "cancel", "exit", "missing_binary"])
async def test_ffmpeg_process_errors_and_cancellation(settings, monkeypatch, tmp_path, failure):
    class Process:
        returncode = None
        killed = False
        waits = 0

        async def wait(self):
            self.waits += 1
            if self.waits == 1:
                if failure == "timeout":
                    raise TimeoutError()
                if failure == "cancel":
                    raise asyncio.CancelledError()
            self.returncode = 1
            return self.returncode

        def kill(self):
            self.killed = True

    process = Process()

    async def spawn(*args, **kwargs):
        assert "-nostdin" in args and "90.1" in args
        if failure == "missing_binary":
            raise FileNotFoundError()
        return process

    monkeypatch.setattr("gym.ai.asyncio.create_subprocess_exec", spawn)
    async with httpx.AsyncClient() as client:
        with pytest.raises(asyncio.CancelledError if failure == "cancel" else VoiceError):
            await AI(client, settings)._convert(tmp_path / "voice.ogg", tmp_path / "voice.wav")
    if failure in {"timeout", "cancel"}:
        assert process.killed and process.waits == 2


@pytest.mark.asyncio
async def test_real_ffmpeg_conversion(settings, tmp_path, ogg):
    source = tmp_path / "source.ogg"
    source.write_bytes(ogg)
    async with httpx.AsyncClient() as client:
        target = tmp_path / "voice.wav"
        await AI(client, settings)._convert(source, target)
    with wave.open(str(target), "rb") as result:
        assert result.getframerate() == 16000
        assert result.getnchannels() == 1
        assert result.getnframes() > 0


async def test_gateway_content_without_optional_finish_metadata(settings):
    payload = {"choices": [{"message": {"content": json.dumps({"commands": [command()]})}}]}
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    ) as client:
        assert (await AI(client, settings).parse("жим 50,5 на 10", {})).commands[0].sets[0].reps == 10


@pytest.mark.parametrize(
    "data",
    [
        command(question="Сколько повторов?"),
        command(action="clarify", question="  "),
        command(sets=[dict(command()["sets"][0], load_kind="bodyweight")]),
    ],
)
def test_command_rejects_contradictory_fields(data):
    with pytest.raises(ValidationError):
        WorkoutCommand.model_validate(data)
