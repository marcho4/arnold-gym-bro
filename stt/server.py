"""Local Russian speech recognition for the bot's multipart WAV requests."""

import wave
from threading import Lock

import numpy as np
import onnx_asr
import onnxruntime as ort
from flask import Flask, abort, request
from waitress import serve

MODEL = "gigaam-v3-e2e-ctc"
RATE = 16_000
MAX_FRAMES = 90 * RATE
MAX_BODY = MAX_FRAMES * 2 + 64 * 1024  # WAV header and multipart fields


def decode_wav(stream):
    try:
        with wave.open(stream, "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
                abort(400, "Expected 16 kHz mono PCM16 WAV")
            frames = wav.getnframes()
            if not 0 < frames <= MAX_FRAMES:
                abort(400, "Expected up to 90 seconds of audio")
            pcm = wav.readframes(frames)
            if len(pcm) != frames * 2:
                abort(400, "Incomplete WAV")
    except (EOFError, wave.Error):
        abort(400, "Invalid WAV")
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
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_BODY
    inference = Lock()

    @app.get("/health")
    def health():
        return {"model": MODEL}

    @app.post("/v1/audio/transcriptions")
    def transcribe():
        if request.form.get("model") != MODEL:
            abort(400, "Unknown model")
        if (
            request.form.get("language", "ru") != "ru"
            or request.form.get("response_format", "json") != "json"
        ):
            abort(400, "Expected Russian audio and a JSON response")
        upload = request.files.get("file")
        if upload is None:
            abort(400, "Missing WAV file")
        audio = decode_wav(upload.stream)
        with inference:
            text = " ".join(model.recognize(chunk) for chunk in segments(audio)).strip()
        if not text:
            abort(422, "No speech recognized")
        return {"text": text}

    return app


if __name__ == "__main__":
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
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
    serve(create_app(model), host="0.0.0.0", port=8080, max_request_body_size=MAX_BODY)
