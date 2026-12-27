import array
import asyncio
import importlib.util
import io
import logging
import shutil
import struct
import subprocess
import sys
import types
import wave
from pathlib import Path
from typing import Any

import httpx
import pytest

from gym.application.ports import MAX_VOICE_BYTES, MAX_VOICE_SECONDS, SpeechError
from gym.infrastructure import speech as speech_mod
from gym.infrastructure.speech import (
    FFMPEG_TIMEOUT,
    MAX_PCM_BYTES,
    RATE,
    HttpSpeechToText,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
STT_SERVER_PATH = REPO_ROOT / "stt" / "server.py"
COMPOSE_STT_PATH = REPO_ROOT / "compose.stt.yaml"


def _gateway(*responses):
    queue, seen = list(responses), []

    def handle(request):
        seen.append(request)
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    return client, seen


def _make_wav(
    pcm: bytes,
    *,
    channels: int = 1,
    sampwidth: int = 2,
    framerate: int = RATE,
) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(sampwidth)
        wav.setframerate(framerate)
        wav.writeframes(pcm)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# HttpSpeechToText: WAV wrapping, guards, HTTP transport & safe logging
# ---------------------------------------------------------------------------


def test_wrap_wav_produces_valid_16khz_mono_pcm16_wav():
    samples = struct.pack("<8h", -32768, -1000, -1, 0, 1, 1000, 16384, 32767)
    wav_bytes = HttpSpeechToText._wrap_wav(samples)
    assert len(wav_bytes) == 44 + len(samples)
    with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == RATE
        assert wav.getnframes() == 8
        assert wav.readframes(8) == samples


def test_wrap_wav_accepts_exact_90_seconds():
    pcm = b"\x00\x00" * (MAX_VOICE_SECONDS * RATE)
    wav_bytes = HttpSpeechToText._wrap_wav(pcm)
    with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
        assert wav.getnframes() == MAX_VOICE_SECONDS * RATE


@pytest.mark.parametrize(
    ("pcm", "expected_msg"),
    [
        (b"", "voice must be at most 90 seconds"),
        (b"\x00\x01\x02", "invalid converted audio"),
        (b"\x00\x00" * (MAX_VOICE_SECONDS * RATE + 1), "voice must be at most 90 seconds"),
    ],
)
def test_wrap_wav_rejects_invalid_pcm(pcm, expected_msg):
    with pytest.raises(SpeechError, match=expected_msg):
        HttpSpeechToText._wrap_wav(pcm)


@pytest.mark.parametrize("audio", [b"", b"x" * (MAX_VOICE_BYTES + 1)])
async def test_transcribe_rejects_empty_and_oversized_audio_before_convert(monkeypatch, audio):
    called = False

    async def fail_convert(_audio):
        nonlocal called
        called = True
        return b""

    monkeypatch.setattr(HttpSpeechToText, "_convert", staticmethod(fail_convert))
    client, seen = _gateway()
    async with client:
        with pytest.raises(SpeechError, match="voice must be nonempty and at most 8 MiB"):
            await HttpSpeechToText(client, "http://stt/v1", "k", "m").transcribe(audio)
    assert not called and not seen


async def test_transcribe_uploads_wav_and_logs_safe_metadata_only(monkeypatch, caplog):
    wav_bytes = _make_wav(b"\x01\x02" * 160)
    secret_transcript = "секретный жим лёжа 100 на 8"

    async def fake_convert(audio: bytes) -> bytes:
        assert audio == b"fake-ogg-payload"
        return wav_bytes

    monkeypatch.setattr(HttpSpeechToText, "_convert", staticmethod(fake_convert))
    client, seen = _gateway(httpx.Response(200, json={"text": f"  {secret_transcript}  "}))

    with caplog.at_level(logging.INFO, logger=speech_mod.__name__):
        async with client:
            text = await HttpSpeechToText(client, "http://stt/v1/", "secret-key", "gigaam").transcribe(
                b"fake-ogg-payload"
            )

    assert text == secret_transcript
    assert len(seen) == 1
    req = seen[0]
    assert str(req.url) == "http://stt/v1/audio/transcriptions"
    assert req.headers["Authorization"] == "Bearer secret-key"
    assert b'name="model"' in req.content and b"gigaam" in req.content
    assert b'name="language"' in req.content and b"ru" in req.content
    assert b'name="response_format"' in req.content and b"json" in req.content
    assert wav_bytes in req.content

    messages = [record.getMessage() for record in caplog.records]
    assert any(
        f"stt_done ogg_bytes={len(b'fake-ogg-payload')} wav_bytes={len(wav_bytes)}" in m
        and "convert_ms=" in m
        and "stt_ms=" in m
        and "total_ms=" in m
        for m in messages
    )
    assert all(secret_transcript not in m and "секретный" not in m for m in messages)


@pytest.mark.parametrize(
    ("responses", "expected_msg"),
    [
        ([httpx.Response(401)], "transcription request failed"),
        ([httpx.Response(503), httpx.Response(503)], "transcription request failed"),
        ([httpx.ReadTimeout("slow")], "transcription request failed"),
        ([httpx.Response(200, content=b"not json")], "invalid transcript"),
        ([httpx.Response(200, json={"wrong": "key"})], "invalid transcript"),
        ([httpx.Response(200, json={"text": 123})], "invalid transcript"),
        ([httpx.Response(200, json={"text": "   "})], "invalid transcript"),
    ],
)
async def test_transcribe_http_and_payload_errors(monkeypatch, responses, expected_msg):
    async def no_sleep(_seconds):
        pass

    async def fake_convert(_audio: bytes) -> bytes:
        return _make_wav(b"\x00\x00" * 160)

    monkeypatch.setattr("gym.infrastructure.llm.client.asyncio.sleep", no_sleep)
    monkeypatch.setattr(HttpSpeechToText, "_convert", staticmethod(fake_convert))
    client, _ = _gateway(*responses)
    async with client:
        with pytest.raises(SpeechError, match=expected_msg):
            await HttpSpeechToText(client, "http://stt/v1", "", "m").transcribe(b"ogg")


async def test_transcribe_wraps_unexpected_oserror(monkeypatch):
    async def broken_convert(_audio: bytes) -> bytes:
        raise OSError("pipe failure")

    monkeypatch.setattr(HttpSpeechToText, "_convert", staticmethod(broken_convert))
    client, seen = _gateway()
    async with client:
        with pytest.raises(SpeechError, match="voice processing failed"):
            await HttpSpeechToText(client, "http://stt/v1", "", "m").transcribe(b"ogg")
    assert not seen


# ---------------------------------------------------------------------------
# HttpSpeechToText._convert: ffmpeg pipe flags, byte caps, deadlocks, cleanup
# ---------------------------------------------------------------------------


class _FakeStdin:
    def __init__(self, *, fail_with: Exception | None = None):
        self.written = bytearray()
        self.closed = False
        self.fail_with = fail_with

    def write(self, data):
        if self.fail_with is not None:
            raise self.fail_with
        self.written.extend(data)

    async def drain(self):
        await asyncio.sleep(0)
        if self.fail_with is not None:
            raise self.fail_with

    def is_closing(self):
        return self.closed

    def close(self):
        self.closed = True

    async def wait_closed(self):
        await asyncio.sleep(0)


class _FakeStdout:
    def __init__(self, chunks: list[bytes]):
        self._chunks = list(chunks)
        self.bytes_delivered = 0

    async def read(self, n: int = -1) -> bytes:
        await asyncio.sleep(0)
        if not self._chunks:
            return b""
        chunk = self._chunks[0]
        if n > 0 and len(chunk) > n:
            part = chunk[:n]
            self._chunks[0] = chunk[n:]
        else:
            part = self._chunks.pop(0)
        self.bytes_delivered += len(part)
        return part


class _InfiniteStdout:
    def __init__(self, chunk_size: int = 65_536):
        self._chunk = b"\x00\x01" * (chunk_size // 2)
        self.bytes_delivered = 0
        self.reads = 0

    async def read(self, n: int = -1) -> bytes:
        await asyncio.sleep(0)
        self.reads += 1
        size = len(self._chunk) if n <= 0 else min(n, len(self._chunk))
        self.bytes_delivered += size
        return self._chunk[:size]


class _FakeProcess:
    def __init__(self, stdin, stdout, returncode: int = 0):
        self.stdin = stdin
        self.stdout = stdout
        self._final_rc = returncode
        self.returncode: int | None = None
        self.killed = False
        self.waited = False

    def kill(self):
        self.killed = True
        self.returncode = -9

    async def wait(self):
        self.waited = True
        if self.returncode is None:
            self.returncode = self._final_rc
        return self.returncode


async def test_convert_invokes_expected_ffmpeg_pipe_flags(monkeypatch):
    pcm = struct.pack("<4h", 10, -20, 30, -40)
    captured: dict[str, Any] = {}
    proc = _FakeProcess(_FakeStdin(), _FakeStdout([pcm]))

    async def fake_exec(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    wav_bytes = await HttpSpeechToText._convert(b"ogg-input")

    assert captured["args"] == (
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-filter_threads", "1", "-protocol_whitelist", "pipe",
        "-f", "ogg", "-threads", "1", "-i", "pipe:0",
        "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000",
        "-f", "s16le", "-c:a", "pcm_s16le",
        "-threads", "1", "-t", f"{MAX_VOICE_SECONDS}.1", "pipe:1",
    )
    assert captured["kwargs"] == {
        "stdin": asyncio.subprocess.PIPE,
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.DEVNULL,
    }
    assert bytes(proc.stdin.written) == b"ogg-input"
    assert proc.stdin.closed and proc.waited and not proc.killed
    with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
        assert wav.readframes(4) == pcm


async def test_convert_missing_ffmpeg_raises_speech_error(monkeypatch):
    async def missing_exec(*_args, **_kwargs):
        raise FileNotFoundError("ffmpeg")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", missing_exec)
    with pytest.raises(SpeechError, match="FFmpeg could not be started"):
        await HttpSpeechToText._convert(b"ogg")


async def test_convert_nonzero_exit_and_broken_pipe_raise_speech_error(monkeypatch):
    for exc in (None, BrokenPipeError("epipe"), ConnectionResetError("reset")):
        proc = _FakeProcess(_FakeStdin(fail_with=exc), _FakeStdout([]), returncode=1)

        async def fake_exec(*_args, _proc=proc, **_kwargs):
            return _proc

        monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
        with pytest.raises(SpeechError, match="FFmpeg could not decode the voice recording"):
            await HttpSpeechToText._convert(b"bad-ogg" * 20_000)
        assert proc.stdin.closed and proc.waited


async def test_convert_enforces_hard_stdout_cap_and_kills_process(monkeypatch):
    stdout = _InfiniteStdout()
    proc = _FakeProcess(_FakeStdin(), stdout, returncode=0)

    async def fake_exec(*_args, **_kwargs):
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    with pytest.raises(SpeechError, match="voice must be at most 90 seconds"):
        await HttpSpeechToText._convert(b"long-ogg" * 10_000)

    assert proc.killed is True
    assert proc.waited is True
    assert proc.stdin.closed is True
    assert stdout.bytes_delivered <= MAX_PCM_BYTES


async def test_convert_pipe_deadlock_safety_with_real_os_pipes(monkeypatch):
    """Stream 512 KiB in and 1 MiB out simultaneously over real OS pipes (>64 KiB kernel buffer)."""
    real_exec = asyncio.create_subprocess_exec
    worker_code = (
        "import sys\n"
        "while True:\n"
        "    chunk = sys.stdin.buffer.read(8192)\n"
        "    if not chunk:\n"
        "        break\n"
        "    sys.stdout.buffer.write(b'\\x01\\x00' * len(chunk))\n"
        "    sys.stdout.buffer.flush()\n"
    )

    async def spawn_worker(*_args, **kwargs):
        return await real_exec(sys.executable, "-c", worker_code, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_worker)
    payload = b"A" * (512 * 1024)
    wav_bytes = await HttpSpeechToText._convert(payload)

    expected_pcm_len = len(payload) * 2
    assert len(wav_bytes) == 44 + expected_pcm_len
    with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
        assert wav.getnframes() == len(payload)
        assert wav.getframerate() == RATE


async def test_convert_over_90s_kills_real_subprocess_immediately(monkeypatch):
    real_exec = asyncio.create_subprocess_exec
    spawned: list[asyncio.subprocess.Process] = []
    # Attempts to emit 16 MiB of PCM (~500s) without reading stdin while parent writes 512 KiB;
    # _convert must reject past 90s, cancel the blocked stdin writer, and kill/reap cleanly.
    flood_code = (
        "import sys\n"
        "chunk = b'\\x00\\x00' * 32768\n"
        "for _ in range(256):\n"
        "    try:\n"
        "        sys.stdout.buffer.write(chunk)\n"
        "        sys.stdout.buffer.flush()\n"
        "    except BrokenPipeError:\n"
        "        break\n"
    )

    async def spawn_flood(*_args, **kwargs):
        proc = await real_exec(sys.executable, "-c", flood_code, **kwargs)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_flood)
    with pytest.raises(SpeechError, match="voice must be at most 90 seconds"):
        await HttpSpeechToText._convert(b"O" * (512 * 1024))

    assert len(spawned) == 1
    assert spawned[0].returncode is not None


async def test_convert_timeout_kills_and_reaps_real_subprocess(monkeypatch):
    real_exec = asyncio.create_subprocess_exec
    spawned: list[asyncio.subprocess.Process] = []

    async def spawn_sleeper(*_args, **kwargs):
        proc = await real_exec(sys.executable, "-c", "import time; time.sleep(30)", **kwargs)
        spawned.append(proc)
        return proc

    assert FFMPEG_TIMEOUT == 30
    monkeypatch.setattr(speech_mod, "FFMPEG_TIMEOUT", 0.15)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_sleeper)

    with pytest.raises(SpeechError, match="FFmpeg conversion timed out"):
        await HttpSpeechToText._convert(b"slow-ogg")

    assert len(spawned) == 1
    assert spawned[0].returncode is not None
    assert spawned[0].returncode != 0


async def test_convert_cancellation_kills_and_reaps_real_subprocess(monkeypatch):
    real_exec = asyncio.create_subprocess_exec
    started = asyncio.Event()
    spawned: list[asyncio.subprocess.Process] = []

    async def spawn_sleeper(*_args, **kwargs):
        proc = await real_exec(sys.executable, "-c", "import time; time.sleep(30)", **kwargs)
        spawned.append(proc)
        started.set()
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_sleeper)
    task = asyncio.create_task(HttpSpeechToText._convert(b"cancel-me"))
    await started.wait()
    await asyncio.sleep(0.05)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert len(spawned) == 1
    assert spawned[0].returncode is not None
    assert spawned[0].returncode != 0


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
async def test_convert_real_ffmpeg_end_to_end_and_duration_limit():
    short_ogg = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-filter_threads", "1",
            "-f", "s16le", "-ar", "16000", "-ac", "1", "-i", "pipe:0",
            "-threads", "1", "-c:a", "libopus", "-f", "ogg", "pipe:1",
        ],
        input=bytes(3200),
        timeout=30,
    )
    wav_bytes = await HttpSpeechToText._convert(short_ogg)
    with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
        assert wav.getframerate() == RATE
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert 0 < wav.getnframes() <= MAX_VOICE_SECONDS * RATE

    long_ogg = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-filter_threads", "1",
            "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
            "-t", "91", "-threads", "1", "-c:a", "libopus", "-b:a", "16k",
            "-f", "ogg", "pipe:1",
        ],
        timeout=30,
    )
    with pytest.raises(SpeechError, match="voice must be at most 90 seconds"):
        await HttpSpeechToText._convert(long_ogg)


# ---------------------------------------------------------------------------
# stt/server.py: lightweight test loader (works with or without ORT/FastAPI/NumPy)
# ---------------------------------------------------------------------------


class _FakeGraphOptLevel:
    ORT_ENABLE_ALL = 99


class _FakeSessionOptions:
    def __init__(self):
        self.intra_op_num_threads: int | None = None
        self.inter_op_num_threads: int | None = None
        self.enable_cpu_mem_arena: bool | None = None
        self.enable_mem_pattern: bool | None = None
        self.graph_optimization_level: Any = None
        self.config_entries: dict[str, str] = {}

    def add_session_config_entry(self, key: str, value: str) -> None:
        self.config_entries[key] = value


class _FakeArray:
    """Minimal 1D/2D float array stub used only when NumPy is not installed in .venv."""

    def __init__(self, data: list[Any], dtype: str = "float32", shape: tuple[int, ...] | None = None):
        self._data = data
        self.dtype = dtype
        self.shape = shape if shape is not None else (len(data),)

    def __len__(self) -> int:
        return self.shape[0]

    def astype(self, dtype: str) -> "_FakeArray":
        return _FakeArray([float(x) for x in self._data], dtype=dtype)

    def __itruediv__(self, scalar: float) -> "_FakeArray":
        self._data = [x / scalar for x in self._data]
        return self

    def __getitem__(self, item):
        if isinstance(item, slice):
            return _FakeArray(self._data[item], dtype=self.dtype)
        return self._data[item]

    def __setitem__(self, item, value):
        if isinstance(item, slice):
            vals = value._data if isinstance(value, _FakeArray) else list(value)
            self._data[item] = vals
        else:
            self._data[item] = value

    def reshape(self, rows: int, cols: int) -> "_FakeArray":
        if rows == -1:
            rows = len(self._data) // cols
        matrix = [self._data[i * cols : (i + 1) * cols] for i in range(rows)]
        return _FakeArray(matrix, dtype=self.dtype, shape=(rows, cols))

    def argmin(self) -> int:
        return min(range(len(self._data)), key=lambda i: self._data[i])

    def tolist(self) -> list[Any]:
        return list(self._data)


def _build_fake_numpy() -> types.ModuleType:
    mod = types.ModuleType("numpy")
    mod.float32 = "float32"

    def zeros(n: int, dtype: str = "float32") -> _FakeArray:
        return _FakeArray([0.0] * n, dtype=dtype)

    def frombuffer(buf: bytes, dtype: str = "<i2") -> _FakeArray:
        assert dtype == "<i2"
        arr = array.array("h")
        arr.frombytes(buf)
        if sys.byteorder != "little":
            arr.byteswap()
        return _FakeArray(list(arr), dtype="int16")

    def einsum(subscripts: str, a: _FakeArray, b: _FakeArray) -> _FakeArray:
        assert subscripts == "ij,ij->i"
        out = [sum(x * y for x, y in zip(row_a, row_b)) for row_a, row_b in zip(a._data, b._data)]
        return _FakeArray(out, dtype=a.dtype)

    mod.zeros = zeros
    mod.frombuffer = frombuffer
    mod.einsum = einsum
    return mod


def _build_fake_ort() -> types.ModuleType:
    mod = types.ModuleType("onnxruntime")
    mod.SessionOptions = _FakeSessionOptions
    mod.GraphOptimizationLevel = _FakeGraphOptLevel
    return mod


def _build_fake_fastapi() -> tuple[types.ModuleType, types.ModuleType]:
    class FakeHTTPException(Exception):
        def __init__(self, status_code: int, detail: str):
            super().__init__(detail)
            self.status_code = status_code
            self.detail = detail

    class FakeFastAPI:
        def __init__(self, **_kwargs):
            self.routes: dict[tuple[str, str], Any] = {}
            self.middlewares: list[tuple[Any, dict[str, Any]]] = []

        def add_middleware(self, cls, **kwargs):
            self.middlewares.append((cls, kwargs))

        def get(self, path: str):
            def decorator(fn):
                self.routes[("GET", path)] = fn
                return fn

            return decorator

        def post(self, path: str):
            def decorator(fn):
                self.routes[("POST", path)] = fn
                return fn

            return decorator

    class FakeJSONResponse:
        def __init__(self, content: Any, status_code: int = 200):
            self.content = content
            self.status_code = status_code

        async def __call__(self, _scope, _receive, send):
            await send({"type": "http.response.start", "status": self.status_code})
            await send({"type": "http.response.body", "body": repr(self.content).encode()})

    fastapi_mod = types.ModuleType("fastapi")
    fastapi_mod.FastAPI = FakeFastAPI
    fastapi_mod.Form = lambda **_kwargs: None
    fastapi_mod.HTTPException = FakeHTTPException
    fastapi_mod.UploadFile = object

    responses_mod = types.ModuleType("fastapi.responses")
    responses_mod.JSONResponse = FakeJSONResponse
    return fastapi_mod, responses_mod


def _load_stt_server(monkeypatch, *, force_fake_ort: bool = True, force_fake_fastapi: bool = False):
    """Load stt/server.py cleanly, stubbing only packages absent from .venv during import."""
    injected: dict[str, types.ModuleType] = {}
    if importlib.util.find_spec("numpy") is None:
        injected["numpy"] = _build_fake_numpy()
    if force_fake_ort or importlib.util.find_spec("onnxruntime") is None:
        injected["onnxruntime"] = _build_fake_ort()
    if importlib.util.find_spec("onnx_asr") is None:
        injected["onnx_asr"] = types.ModuleType("onnx_asr")
    if importlib.util.find_spec("uvicorn") is None:
        injected["uvicorn"] = types.ModuleType("uvicorn")
    if force_fake_fastapi or importlib.util.find_spec("fastapi") is None:
        fastapi_mod, responses_mod = _build_fake_fastapi()
        injected["fastapi"] = fastapi_mod
        injected["fastapi.responses"] = responses_mod

    spec = importlib.util.spec_from_file_location("_test_stt_server", STT_SERVER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as scoped:
        for name, stub in injected.items():
            scoped.setitem(sys.modules, name, stub)
        spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# stt/server.py tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cpu_count", "expected_intra"),
    [(1, 1), (2, 2), (3, 3), (4, 4), (8, 4), (16, 4), (None, 2), (0, 2)],
)
def test_build_session_options_fast_default_and_cpu_scaling(monkeypatch, cpu_count, expected_intra):
    server = _load_stt_server(monkeypatch, force_fake_ort=True)
    options = server.build_session_options(env={}, cpu_count=cpu_count)

    assert options.intra_op_num_threads == expected_intra
    assert options.inter_op_num_threads == 1
    assert options.enable_cpu_mem_arena is True
    assert options.enable_mem_pattern is True
    assert options.graph_optimization_level == server.ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    assert "session.disable_prepacking" not in options.config_entries


@pytest.mark.parametrize("low_mem_val", ["1", "true", "TRUE", "yes", " Yes "])
def test_build_session_options_low_memory_mode(monkeypatch, low_mem_val):
    server = _load_stt_server(monkeypatch, force_fake_ort=True)
    options = server.build_session_options(
        env={
            "STT_INTRA_OP_THREADS": "3",
            "STT_INTER_OP_THREADS": "2",
            "STT_LOW_MEMORY": low_mem_val,
        },
        cpu_count=8,
    )

    assert options.intra_op_num_threads == 3
    assert options.inter_op_num_threads == 2
    assert options.enable_cpu_mem_arena is False
    assert options.enable_mem_pattern is False
    assert options.config_entries["session.disable_prepacking"] == "1"


@pytest.mark.parametrize("low_mem_val", ["", "0", "false", "no", "off"])
def test_build_session_options_falsy_low_memory_uses_fast_mode(monkeypatch, low_mem_val):
    server = _load_stt_server(monkeypatch, force_fake_ort=True)
    options = server.build_session_options(
        env={"STT_INTRA_OP_THREADS": "   ", "STT_LOW_MEMORY": low_mem_val},
        cpu_count=6,
    )
    assert options.intra_op_num_threads == 4
    assert options.enable_cpu_mem_arena is True
    assert options.enable_mem_pattern is True
    assert "session.disable_prepacking" not in options.config_entries


@pytest.mark.parametrize(
    ("var", "value"),
    [
        ("STT_INTRA_OP_THREADS", "0"),
        ("STT_INTRA_OP_THREADS", "-2"),
        ("STT_INTRA_OP_THREADS", "four"),
        ("STT_INTER_OP_THREADS", "0"),
        ("STT_INTER_OP_THREADS", "-1"),
        ("STT_INTER_OP_THREADS", "abc"),
    ],
)
def test_build_session_options_rejects_invalid_thread_env(monkeypatch, var, value):
    server = _load_stt_server(monkeypatch, force_fake_ort=True)
    with pytest.raises(ValueError, match=var):
        server.build_session_options(env={var: value}, cpu_count=4)


def test_build_session_options_defaults_read_live_os_environ_and_cpu_count(monkeypatch):
    server = _load_stt_server(monkeypatch, force_fake_ort=True)
    monkeypatch.delenv("STT_INTRA_OP_THREADS", raising=False)
    monkeypatch.delenv("STT_INTER_OP_THREADS", raising=False)
    monkeypatch.setenv("STT_LOW_MEMORY", "yes")
    monkeypatch.setattr(server.os, "cpu_count", lambda: 8)

    options = server.build_session_options()
    assert options.intra_op_num_threads == 4
    assert options.inter_op_num_threads == 1
    assert options.enable_cpu_mem_arena is False
    assert options.enable_mem_pattern is False
    assert options.config_entries["session.disable_prepacking"] == "1"


def test_warmup_model_runs_half_second_silence_and_suppresses_output(monkeypatch, caplog):
    server = _load_stt_server(monkeypatch)
    seen_inputs = []

    class FakeModel:
        def __init__(self, reply: str):
            self.reply = reply

        def recognize(self, audio):
            seen_inputs.append(audio)
            return self.reply

    with caplog.at_level(logging.INFO, logger=server.log.name):
        assert server.warmup_model(FakeModel("")) is None
        assert server.warmup_model(FakeModel("случайный шум")) is None

    assert len(seen_inputs) == 2
    for arr in seen_inputs:
        assert len(arr) == server.RATE // 2
        assert str(arr.dtype) == "float32"
        values = arr.tolist()
        assert all(v == 0.0 for v in values)

    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 2
    assert all("stt_warmup_done warmup_ms=" in m for m in messages)
    assert all("случайный шум" not in m for m in messages)


def test_segments_short_exact_and_pause_split(monkeypatch):
    server = _load_stt_server(monkeypatch)
    rate = server.RATE
    window = rate // 10

    # 1. Short tail (< 0.1s) is zero-padded to RATE // 10.
    short = server.np.frombuffer(struct.pack("<4h", 1000, -1000, 500, -500), dtype="<i2").astype(
        server.np.float32
    )
    (padded,) = list(server.segments(short))
    assert len(padded) == window
    assert padded.tolist()[:4] == short.tolist()
    assert all(v == 0.0 for v in padded.tolist()[4:])

    # 2. Exact 10.0s produces a single unsplit chunk.
    exact = server.np.zeros(10 * rate, dtype=server.np.float32)
    chunks = list(server.segments(exact))
    assert len(chunks) == 1 and len(chunks[0]) == 10 * rate

    # 3. 12.0s audio with a quiet 0.1s pause at index 13 inside [7s, 10s] splits at its midpoint.
    total = 12 * rate
    pause_window = 13
    pause_start = 7 * rate + pause_window * window
    pause_end = pause_start + window
    samples = [0.5] * total
    for i in range(pause_start, pause_end):
        samples[i] = 0.0
    if hasattr(server.np, "array"):
        audio = server.np.array(samples, dtype=server.np.float32)
    else:
        audio = _FakeArray(samples, dtype=server.np.float32)

    chunks = list(server.segments(audio))
    expected_split = pause_start + window // 2
    assert len(chunks) == 2
    assert len(chunks[0]) == expected_split
    assert len(chunks[1]) == total - expected_split
    assert chunks[0].tolist() + chunks[1].tolist() == samples

    # 4. 25.0s audio produces multiple chunks, each <= 10s, concatenating back identically.
    long_samples = [0.25] * (25 * rate)
    long_audio = (
        server.np.array(long_samples, dtype=server.np.float32)
        if hasattr(server.np, "array")
        else _FakeArray(long_samples, dtype=server.np.float32)
    )
    long_chunks = list(server.segments(long_audio))
    assert len(long_chunks) >= 3
    assert all(window <= len(chunk) <= 10 * rate for chunk in long_chunks)
    assert sum(len(chunk) for chunk in long_chunks) == len(long_samples)


def test_decode_wav_validates_format_and_normalizes_pcm16(monkeypatch):
    server = _load_stt_server(monkeypatch)
    pcm = struct.pack("<4h", -32768, 0, 16384, -16384)
    audio = server.decode_wav(io.BytesIO(_make_wav(pcm)))
    assert str(audio.dtype) == "float32"
    assert audio.tolist() == pytest.approx([-1.0, 0.0, 0.5, -0.5])

    bad_streams = [
        io.BytesIO(b"not a wav"),
        io.BytesIO(_make_wav(pcm, framerate=8000)),
        io.BytesIO(_make_wav(pcm, channels=2)),
        io.BytesIO(_make_wav(b"")),
        io.BytesIO(_make_wav(pcm)[:-2]),  # truncated data
    ]
    for stream in bad_streams:
        with pytest.raises(server.HTTPException) as exc_info:
            server.decode_wav(stream)
        assert exc_info.value.status_code == 400


def test_transcribe_endpoint_logs_safe_timing_and_never_logs_transcript(monkeypatch, caplog):
    server = _load_stt_server(monkeypatch, force_fake_fastapi=True)
    secret = "секретная тренировка 120 на 5"

    class FakeModel:
        def __init__(self, reply: str):
            self.reply = reply
            self.calls = 0

        def recognize(self, _chunk):
            self.calls += 1
            return self.reply

    model = FakeModel(secret)
    app = server.create_app(model)
    assert app.routes[("GET", "/health")]() == {"model": server.MODEL}

    transcribe_fn = app.routes[("POST", "/v1/audio/transcriptions")]
    wav_1_5s = _make_wav(b"\x00\x00" * int(1.5 * server.RATE))
    upload = types.SimpleNamespace(file=io.BytesIO(wav_1_5s))

    with caplog.at_level(logging.INFO, logger=server.log.name):
        result = transcribe_fn(
            file=upload,
            model_name=server.MODEL,
            language="ru",
            response_format="json",
        )

    assert result == {"text": secret}
    assert model.calls == 1
    messages = [record.getMessage() for record in caplog.records]
    assert any("stt_request audio_sec=1.50 chunks=1 infer_ms=" in m for m in messages)
    assert all(secret not in m and "секрет" not in m for m in messages)

    # Empty recognition raises 422 while still logging safe timing only.
    empty_app = server.create_app(FakeModel("   "))
    empty_fn = empty_app.routes[("POST", "/v1/audio/transcriptions")]
    with pytest.raises(server.HTTPException) as exc_info:
        empty_fn(
            file=types.SimpleNamespace(file=io.BytesIO(wav_1_5s)),
            model_name=server.MODEL,
            language="ru",
            response_format="json",
        )
    assert exc_info.value.status_code == 422


async def test_body_limit_rejects_oversized_content_length_and_stream(monkeypatch):
    server = _load_stt_server(monkeypatch, force_fake_fastapi=True)

    async def inner_app(scope, receive, send):
        while True:
            msg = await receive()
            if not msg.get("more_body", False):
                break
        await send({"type": "http.response.start", "status": 200})

    middleware = server.BodyLimit(inner_app, limit=10)

    # 1. Oversized Content-Length header rejected immediately with 413.
    sent = []

    async def send(msg):
        sent.append(msg)

    async def unused_receive():
        raise AssertionError("should not read body")

    await middleware({"type": "http", "headers": [(b"content-length", b"11")]}, unused_receive, send)
    assert sent[0]["status"] == 413

    # 2. Chunked stream without Content-Length exceeding limit rejected with 413.
    sent.clear()
    chunks = iter([
        {"type": "http.request", "body": b"123456", "more_body": True},
        {"type": "http.request", "body": b"78901", "more_body": False},
    ])

    async def receive_chunks():
        return next(chunks)

    await middleware({"type": "http", "headers": []}, receive_chunks, send)
    assert sent[0]["status"] == 413


def test_compose_stt_yaml_exposes_onnx_tuning_env_vars():
    content = COMPOSE_STT_PATH.read_text(encoding="utf-8")
    assert "STT_INTRA_OP_THREADS: ${STT_INTRA_OP_THREADS:-}" in content
    assert "STT_INTER_OP_THREADS: ${STT_INTER_OP_THREADS:-1}" in content
    assert "STT_LOW_MEMORY: ${STT_LOW_MEMORY:-false}" in content
