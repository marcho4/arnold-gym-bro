"""Speech recognition: Telegram OGG → 16 kHz mono WAV (FFmpeg) → transcription API."""

from __future__ import annotations

import asyncio
import tempfile
import wave
from pathlib import Path

import httpx

from ..application.ports import MAX_VOICE_BYTES, MAX_VOICE_SECONDS, SpeechError
from .llm.client import GatewayError, post

FFMPEG_TIMEOUT = 30
STT_TIMEOUT = httpx.Timeout(connect=10, read=120, write=30, pool=10)
RATE = 16000


class HttpSpeechToText:
    """Temporary audio files are always removed; transcripts are never logged."""

    def __init__(self, client: httpx.AsyncClient, base_url: str, api_key: str, model: str):
        self.client = client
        self.url = base_url.rstrip("/") + "/audio/transcriptions"
        self.api_key, self.model = api_key, model

    async def transcribe(self, audio: bytes) -> str:
        if not audio or len(audio) > MAX_VOICE_BYTES:
            raise SpeechError("voice must be nonempty and at most 8 MiB")
        try:
            with tempfile.TemporaryDirectory(prefix="gym-voice-") as temp:
                source, target = Path(temp) / "voice.ogg", Path(temp) / "voice.wav"
                source.write_bytes(audio)
                await self._convert(source, target)
                try:
                    with wave.open(str(target), "rb") as wav:
                        frames, rate = wav.getnframes(), wav.getframerate()
                        if rate != RATE or not 0 < frames <= MAX_VOICE_SECONDS * rate:
                            raise SpeechError("voice must be at most 90 seconds")
                    wav_bytes = target.read_bytes()
                except (OSError, EOFError, wave.Error) as exc:
                    raise SpeechError("invalid converted audio") from exc
                response = await post(
                    self.client,
                    self.url,
                    self.api_key,
                    timeout=STT_TIMEOUT,
                    data={"model": self.model, "language": "ru", "response_format": "json"},
                    files={"file": ("voice.wav", wav_bytes, "audio/wav")},
                )
                try:
                    text = response.json()["text"]
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError("empty transcript")
                    return text.strip()
                except (ValueError, KeyError, TypeError) as exc:
                    raise SpeechError("invalid transcript") from exc
        except SpeechError:
            raise
        except GatewayError as exc:
            raise SpeechError("transcription request failed") from exc
        except OSError as exc:
            raise SpeechError("voice processing failed") from exc

    @staticmethod
    async def _convert(source: Path, target: Path) -> None:
        try:
            process = await asyncio.create_subprocess_exec(
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-filter_threads", "1", "-y", "-protocol_whitelist", "file,pipe",
                "-f", "ogg", "-threads", "1", "-i", str(source),
                "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(RATE), "-c:a", "pcm_s16le",
                "-threads", "1", "-t", f"{MAX_VOICE_SECONDS}.1", str(target),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except OSError as exc:
            raise SpeechError("FFmpeg could not be started") from exc
        try:
            await asyncio.wait_for(process.wait(), timeout=FFMPEG_TIMEOUT)
        except (TimeoutError, asyncio.CancelledError) as exc:
            if process.returncode is None:
                process.kill()
            await process.wait()
            if isinstance(exc, asyncio.CancelledError):
                raise
            raise SpeechError("FFmpeg conversion timed out") from exc
        if process.returncode != 0:
            raise SpeechError("FFmpeg could not decode the voice recording")
