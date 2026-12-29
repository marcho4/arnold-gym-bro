import asyncio
import io
import logging
import time
import wave

import httpx

from ..application.ports import MAX_VOICE_BYTES, MAX_VOICE_SECONDS, SpeechError
from ..application.tracing import current_trace_id, span
from .llm.client import GatewayError, post

log = logging.getLogger(__name__)

FFMPEG_TIMEOUT = 30
STT_TIMEOUT = httpx.Timeout(connect=10, read=120, write=30, pool=10)
RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2
_MAX_VALID_PCM_BYTES = MAX_VOICE_SECONDS * RATE * SAMPLE_WIDTH
MAX_PCM_BYTES = _MAX_VALID_PCM_BYTES + SAMPLE_WIDTH
_IO_CHUNK = 65_536


async def _feed_stdin(stdin: asyncio.StreamWriter, audio: bytes) -> None:
    view = memoryview(audio)
    try:
        for offset in range(0, len(view), _IO_CHUNK):
            stdin.write(view[offset : offset + _IO_CHUNK])
            await stdin.drain()
    except (BrokenPipeError, ConnectionResetError):
        pass
    except BaseException:
        if not stdin.is_closing():
            stdin.close()
        raise
    if not stdin.is_closing():
        stdin.close()
    try:
        await stdin.wait_closed()
    except (BrokenPipeError, ConnectionResetError):
        pass


async def _read_stdout(stdout: asyncio.StreamReader) -> bytes:
    buf = bytearray()
    while True:
        remaining = MAX_PCM_BYTES - len(buf)
        if remaining <= 0:
            raise SpeechError("voice must be at most 90 seconds")
        chunk = await stdout.read(min(_IO_CHUNK, remaining))
        if not chunk:
            return bytes(buf)
        if len(buf) + len(chunk) > _MAX_VALID_PCM_BYTES:
            raise SpeechError("voice must be at most 90 seconds")
        buf.extend(chunk)


async def _terminate(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass
    # Close pipe transports so a paused StreamReader (after hitting MAX_PCM_BYTES)
    # does not prevent asyncio's BaseSubprocessTransport from finishing wait().
    transport = getattr(process, "_transport", None)
    if transport is not None:
        for fd in (0, 1, 2):
            pipe = transport.get_pipe_transport(fd)
            if pipe is not None and not pipe.is_closing():
                pipe.close()
    await process.wait()


class HttpSpeechToText:

    def __init__(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        api_key: str,
        model: str,
        *,
        send_trace: bool = False,
    ):
        self.client = client
        self.url = base_url.rstrip("/") + "/audio/transcriptions"
        self.api_key, self.model = api_key, model
        self.send_trace = send_trace  # only for our own service, never an external gateway

    async def transcribe(self, audio: bytes) -> str:
        if not audio or len(audio) > MAX_VOICE_BYTES:
            raise SpeechError("voice must be nonempty and at most 8 MiB")
        try:
            started = time.monotonic()
            with span("voice.convert"):
                wav_bytes = await self._convert(audio)
            converted = time.monotonic()
            trace_id = current_trace_id() if self.send_trace else None
            with span("voice.stt", model=self.model):
                response = await post(
                    self.client,
                    self.url,
                    self.api_key,
                    timeout=STT_TIMEOUT,
                    extra_headers={"X-Trace-Id": trace_id} if trace_id else None,
                    data={"model": self.model, "language": "ru", "response_format": "json"},
                    files={"file": ("voice.wav", wav_bytes, "audio/wav")},
                )
            finished = time.monotonic()
            try:
                text = response.json()["text"]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("empty transcript")
                transcript = text.strip()
            except (ValueError, KeyError, TypeError) as exc:
                raise SpeechError("invalid transcript") from exc
            log.info(
                "stt_done ogg_bytes=%d wav_bytes=%d convert_ms=%d stt_ms=%d total_ms=%d",
                len(audio),
                len(wav_bytes),
                round((converted - started) * 1000),
                round((finished - converted) * 1000),
                round((finished - started) * 1000),
            )
            return transcript
        except SpeechError:
            raise
        except GatewayError as exc:
            raise SpeechError("transcription request failed") from exc
        except OSError as exc:
            raise SpeechError("voice processing failed") from exc

    @staticmethod
    def _wrap_wav(pcm: bytes) -> bytes:
        if len(pcm) % SAMPLE_WIDTH != 0:
            raise SpeechError("invalid converted audio")
        frames = len(pcm) // SAMPLE_WIDTH
        if not 0 < frames <= MAX_VOICE_SECONDS * RATE:
            raise SpeechError("voice must be at most 90 seconds")
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setnchannels(CHANNELS)
            wav.setsampwidth(SAMPLE_WIDTH)
            wav.setframerate(RATE)
            wav.writeframes(pcm)
        return buffer.getvalue()

    @staticmethod
    async def _convert(audio: bytes) -> bytes:
        try:
            process = await asyncio.create_subprocess_exec(
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-filter_threads", "1", "-protocol_whitelist", "pipe",
                "-f", "ogg", "-threads", "1", "-i", "pipe:0",
                "-map", "0:a:0", "-vn", "-ac", str(CHANNELS), "-ar", str(RATE),
                "-f", "s16le", "-c:a", "pcm_s16le",
                "-threads", "1", "-t", f"{MAX_VOICE_SECONDS}.1", "pipe:1",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except OSError as exc:
            raise SpeechError("FFmpeg could not be started") from exc

        writer: asyncio.Task[None] | None = None

        async def _communicate() -> bytes:
            nonlocal writer
            assert process.stdin is not None and process.stdout is not None
            writer = asyncio.create_task(_feed_stdin(process.stdin, audio))
            pcm = await _read_stdout(process.stdout)
            await writer
            await process.wait()
            return pcm

        try:
            pcm = await asyncio.wait_for(_communicate(), timeout=FFMPEG_TIMEOUT)
        except BaseException as exc:
            if writer is not None and not writer.done():
                writer.cancel()
            elif writer is None and process.stdin is not None and not process.stdin.is_closing():
                process.stdin.close()
            await _terminate(process)
            if writer is not None:
                await asyncio.gather(writer, return_exceptions=True)
            if isinstance(exc, TimeoutError):
                raise SpeechError("FFmpeg conversion timed out") from exc
            raise

        if process.returncode != 0:
            raise SpeechError("FFmpeg could not decode the voice recording")
        return HttpSpeechToText._wrap_wav(pcm)
