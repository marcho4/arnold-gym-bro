"""Local Russian speech recognition for the bot's multipart WAV requests."""

import wave
from threading import Lock
from typing import Annotated

import numpy as np
import onnx_asr
import onnxruntime as ort
import uvicorn
from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

MODEL = "gigaam-v3-e2e-ctc"
RATE = 16_000
MAX_FRAMES = 90 * RATE
MAX_BODY = MAX_FRAMES * 2 + 64 * 1024  # WAV header and multipart fields


class _BodyTooLarge(Exception):
    pass


class BodyLimit:
    """Reject request bodies over the limit, whether or not Content-Length is sent."""

    def __init__(self, app, limit: int):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        length = dict(scope["headers"]).get(b"content-length")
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
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768


def segments(audio):
    # GigaAM is trained on short utterances. Look for a pause before each split.
    while len(audio) > 10 * RATE:
        start = 7 * RATE
        window = RATE // 10
        candidates = audio[start : 10 * RATE].reshape(-1, window)
        quietest = int(np.mean(candidates**2, axis=1).argmin())
        split = start + quietest * window + window // 2
        yield audio[:split]
        audio = audio[split:]
    # The feature extractor needs a full analysis window even for a short tail.
    if len(audio) < RATE // 10:
        audio = np.pad(audio, (0, RATE // 10 - len(audio)))
    yield audio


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
        file.file.seek(0)
        audio = decode_wav(file.file)
        with inference:
            text = " ".join(model.recognize(chunk) for chunk in segments(audio)).strip()
        if not text:
            raise HTTPException(422, "No speech recognized")
        return {"text": text}

    return app


if __name__ == "__main__":
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.add_session_config_entry("session.disable_prepacking", "1")
    model = onnx_asr.load_model(
        MODEL,
        path="model",
        quantization="int8",
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    uvicorn.run(create_app(model), host="0.0.0.0", port=8080, access_log=False)
