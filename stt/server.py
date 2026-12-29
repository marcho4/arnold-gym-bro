"""Local Russian speech recognition for the bot's multipart WAV requests."""

import logging
import os
import re
import time
import wave
from collections.abc import Mapping
from contextvars import ContextVar
from threading import Lock
from typing import Annotated

import numpy as np
import onnx_asr
import onnxruntime as ort
import uvicorn
from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

log = logging.getLogger(__name__)

MODEL = "gigaam-v3-e2e-ctc"
RATE = 16_000
MAX_FRAMES = 90 * RATE
MAX_BODY = MAX_FRAMES * 2 + 64 * 1024  # WAV header and multipart fields
_UNSET = object()
# The bot's trace ID, so that a request here can be matched with the bot's log.
_trace: ContextVar[str] = ContextVar("trace", default="-")
_TRACE_ID = re.compile(rb"[0-9a-f]{1,32}")
_TRUTHY = frozenset({"1", "true", "yes"})


def _parse_positive_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be a positive integer") from None
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _parse_bool(env: Mapping[str, str], name: str) -> bool:
    return (env.get(name) or "").strip().lower() in _TRUTHY


def build_session_options(
    env: Mapping[str, str] | None = None,
    cpu_count: int | None | object = _UNSET,
):
    source = os.environ if env is None else env
    cores = os.cpu_count() if cpu_count is _UNSET else cpu_count
    default_intra = min(cores if isinstance(cores, int) and cores > 0 else 2, 4)

    options = ort.SessionOptions()
    options.intra_op_num_threads = _parse_positive_int(
        source, "STT_INTRA_OP_THREADS", default_intra
    )
    options.inter_op_num_threads = _parse_positive_int(
        source, "STT_INTER_OP_THREADS", 1
    )
    if _parse_bool(source, "STT_LOW_MEMORY"):
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.add_session_config_entry("session.disable_prepacking", "1")
    else:
        options.enable_cpu_mem_arena = True
        options.enable_mem_pattern = True
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return options


def warmup_model(model) -> None:
    started = time.monotonic()
    _ = model.recognize(np.zeros(RATE // 2, dtype=np.float32))
    log.info("stt_warmup_done warmup_ms=%d", round((time.monotonic() - started) * 1000))


class _BodyTooLarge(Exception):
    pass


class BodyLimit:
    """Reject request bodies over the limit, whether or not Content-Length is sent."""

    def __init__(self, app, limit: int):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        trace = headers.get(b"x-trace-id", b"")
        _trace.set(trace.decode() if _TRACE_ID.fullmatch(trace) else "-")
        length = headers.get(b"content-length")
        if length is not None and (not length.isdigit() or int(length) > self.limit):
            response = JSONResponse({"detail": "Request body too large"}, status_code=413)
            return await response(scope, receive, send)
        received = 0
        started = False

        async def limited():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.limit:
                    raise _BodyTooLarge()
            return message

        async def tracked_send(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, limited, tracked_send)
        except _BodyTooLarge:
            if not started:
                response = JSONResponse({"detail": "Request body too large"}, status_code=413)
                return await response(scope, receive, send)
            raise


def decode_wav(stream):
    try:
        with wave.open(stream, "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
                raise HTTPException(400, "Expected 16 kHz mono PCM16 WAV")
            frames = wav.getnframes()
            if not 0 < frames <= MAX_FRAMES:
                raise HTTPException(400, "Expected up to 90 seconds of audio")
            pcm = wav.readframes(frames)
            if len(pcm) != frames * 2:
                raise HTTPException(400, "Incomplete WAV")
    except (EOFError, wave.Error):
        raise HTTPException(400, "Invalid WAV") from None
    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    audio /= 32768.0
    return audio


def segments(audio):
    # GigaAM is trained on short utterances. Look for a pause before each split.
    max_len = 10 * RATE
    start = 7 * RATE
    window = RATE // 10
    offset = 0
    total = len(audio)
    while total - offset > max_len:
        candidates = audio[offset + start : offset + max_len].reshape(-1, window)
        energies = np.einsum("ij,ij->i", candidates, candidates)
        quietest = int(energies.argmin())
        split = offset + start + quietest * window + window // 2
        yield audio[offset:split]
        offset = split
    tail = audio[offset:]
    # The feature extractor needs a full analysis window even for a short tail.
    if len(tail) < window:
        padded = np.zeros(window, dtype=tail.dtype)
        padded[: len(tail)] = tail
        tail = padded
    yield tail


def create_app(model):
    app = FastAPI(title="GigaAM STT", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(BodyLimit, limit=MAX_BODY)
    inference = Lock()

    @app.get("/health")
    def health():
        return {"model": MODEL}

    # A sync handler: FastAPI parses the form asynchronously, then runs the
    # CPU-bound decoding and inference in its thread pool, off the event loop.
    @app.post("/v1/audio/transcriptions")
    def transcribe(
        file: Annotated[UploadFile | None, Form()] = None,
        model_name: Annotated[str | None, Form(alias="model")] = None,
        language: Annotated[str, Form()] = "ru",
        response_format: Annotated[str, Form()] = "json",
    ):
        if model_name != MODEL:
            raise HTTPException(400, "Unknown model")
        if language != "ru" or response_format != "json":
            raise HTTPException(400, "Expected Russian audio and a JSON response")
        if file is None:
            raise HTTPException(400, "Missing WAV file")
        received = time.monotonic()
        file.file.seek(0)
        audio = decode_wav(file.file)
        chunks = list(segments(audio))
        decoded = time.monotonic()
        with inference:
            started = time.monotonic()
            parts = [model.recognize(chunk) for chunk in chunks]
        infer_ms = round((time.monotonic() - started) * 1000)
        log.info(
            "stt_request audio_sec=%.2f chunks=%d infer_ms=%d wait_ms=%d decode_ms=%d trace=%s",
            len(audio) / RATE,
            len(chunks),
            infer_ms,
            round((started - decoded) * 1000),
            round((decoded - received) * 1000),
            _trace.get(),
        )
        text = " ".join(parts).strip()
        if not text:
            raise HTTPException(422, "No speech recognized")
        return {"text": text}

    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    options = build_session_options()
    model = onnx_asr.load_model(
        MODEL,
        path="model",
        quantization="int8",
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    warmup_model(model)
    uvicorn.run(create_app(model), host="0.0.0.0", port=8080, access_log=False)
