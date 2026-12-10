"""Strict command extraction and bounded voice transcription adapters.

The caller owns the one shared AsyncClient and all Telegram download checks.
No provider responses, transcripts, or credentials are logged here.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import wave
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Annotated, Any, Literal, Mapping, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .prompt import ANALYSIS_PROMPT, SYSTEM_PROMPT
from .analytics import HistoryQuery, HISTORY_TOOL, MAX_QUERIES


MAX_VOICE_BYTES = 8 * 1024 * 1024
MAX_VOICE_SECONDS = 90
FFMPEG_TIMEOUT = 30
HTTP_TIMEOUT = httpx.Timeout(connect=10, read=45, write=30, pool=10)
STT_TIMEOUT = httpx.Timeout(connect=10, read=120, write=30, pool=10)
MAX_RETRY_DELAY = 2.0

PositiveInt = Annotated[int, Field(ge=1)]
PositiveKg = Annotated[float, Field(gt=0, allow_inf_nan=False)]
RIR = Annotated[int, Field(ge=0, le=10)]
LoadKind = Literal["kg", "kg_per_hand", "kg_per_side", "bodyweight"]


class WorkoutSet(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    position: PositiveInt | Literal[-1] | None
    kg: PositiveKg | None
    reps: PositiveInt | None
    load_kind: LoadKind | None
    rir: RIR | None
    note: str | None

    @field_validator("position", mode="before")
    @classmethod
    def strict_position(cls, value: Any) -> Any:
        # Literal[-1] alone would also accept the equal-valued float -1.0.
        if value is not None and type(value) is not int:
            raise ValueError("position must be an integer")
        return value

    @model_validator(mode="after")
    def check_bodyweight(self):
        if self.load_kind == "bodyweight" and self.kg is not None:
            raise ValueError("bodyweight cannot include kg")
        return self


class WorkoutCommand(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    action: Literal["append", "repeat", "edit", "show", "clarify", "analyze"]
    training_date: date | None
    station: str | None
    sets: list[WorkoutSet]
    session_note: str | None
    next_time: str | None
    question: str | None

    @model_validator(mode="after")
    def check_question(self):
        if self.action == "clarify":
            if not self.question or not self.question.strip():
                raise ValueError("clarify requires a question")
        elif self.question is not None:
            raise ValueError("unexpected question on a completed command")
        return self


class WorkoutMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    commands: list[WorkoutCommand] = Field(min_length=1)

    @model_validator(mode="after")
    def separate_analysis(self):
        if any(c.action == "analyze" for c in self.commands):
            if len(self.commands) != 1 or self.commands[0].sets:
                raise ValueError("analysis must be a standalone read-only request")
        return self


class Settings(Protocol):
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    stt_base_url: str
    stt_api_key: str
    stt_model: str


class AIError(Exception):
    """A provider request could not be completed safely."""


class AIResponseError(AIError):
    """The provider returned an unusable or invalid command."""


class VoiceError(AIError):
    """Voice input could not be converted or transcribed."""


def _retry_delay(value: str | None) -> float:
    if value:
        try:
            seconds = float(value)
        except ValueError:
            try:
                seconds = (
                    parsedate_to_datetime(value) - datetime.now(timezone.utc)
                ).total_seconds()
            except (TypeError, ValueError, OverflowError):
                seconds = 0.25
        if seconds != seconds:  # NaN must never reach asyncio.sleep.
            seconds = 0.25
        return max(0.0, min(seconds, MAX_RETRY_DELAY))
    return 0.25


class AI:
    def __init__(self, client: httpx.AsyncClient, settings: Settings):
        self.client = client
        self.settings = settings

    async def _post(
        self, url: str, api_key: str, *, timeout: httpx.Timeout = HTTP_TIMEOUT, **kwargs: Any
    ) -> httpx.Response:
        for attempt in range(2):
            try:
                response = await self.client.post(
                    url,
                    headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
                    timeout=timeout,
                    **kwargs,
                )
            except httpx.HTTPError as exc:
                raise AIError("AI service request failed") from exc
            if attempt == 0 and (response.status_code == 429 or 500 <= response.status_code <= 599):
                delay = _retry_delay(response.headers.get("Retry-After"))
                await response.aclose()
                await asyncio.sleep(delay)
                continue
            if not response.is_success:
                raise AIError(f"AI service HTTP {response.status_code}")
            return response
        raise AssertionError("unreachable")

    async def parse(self, text: str, context: Mapping[str, Any]) -> WorkoutMessage:
        response = await self._post(
            self.settings.llm_base_url.rstrip("/") + "/chat/completions",
            self.settings.llm_api_key,
            json={
                "model": self.settings.llm_model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": json.dumps(
                            {"text": text, "context": context},
                            ensure_ascii=False,
                            allow_nan=False,
                        ),
                    },
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "workout_message_v2",
                        "strict": True,
                        "schema": WorkoutMessage.model_json_schema(),
                    },
                },
            },
        )
        try:
            payload = response.json()
            choices = payload["choices"]
            if not isinstance(choices, list) or not choices:
                raise ValueError("missing choices")
            choice = choices[0]
            if choice.get("finish_reason", "stop") != "stop" or choice.get("error"):
                raise ValueError("incomplete or refused generation")
            message = choice["message"]
            if message.get("refusal"):
                raise ValueError("refused generation")
            content = message["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("missing content")
            return WorkoutMessage.model_validate_json(content)
        except (ValueError, KeyError, TypeError, AttributeError, ValidationError) as exc:
            raise AIResponseError("AI returned an invalid workout command") from exc

    async def analyze(self, text: str, context: Mapping[str, Any], query_history) -> str:
        """Bounded tool loop; the caller binds the owner outside model arguments."""
        messages = [
            {"role": "system", "content": ANALYSIS_PROMPT},
            {"role": "user", "content": json.dumps(
                {"text": text, "context": context}, ensure_ascii=False, allow_nan=False
            )},
        ]
        queries = 0
        pending_pages = set()
        clipped = False
        while True:
            response = await self._post(
                self.settings.llm_base_url.rstrip("/") + "/chat/completions",
                self.settings.llm_api_key,
                json={
                    "model": self.settings.llm_model,
                    "stream": False,
                    "messages": messages,
                    "tools": [HISTORY_TOOL],
                    # The first response must obtain evidence from the database.
                    "tool_choice": "required" if queries == 0 else (
                        "none" if queries >= MAX_QUERIES else "auto"
                    ),
                    "parallel_tool_calls": False,
                    "max_tokens": 2400,
                },
            )
            try:
                choice = response.json()["choices"][0]
                message = choice["message"]
                if message.get("refusal") or choice.get("error"):
                    raise ValueError("refused analysis")
                calls = message.get("tool_calls")
                if calls:
                    if choice.get("finish_reason") != "tool_calls" or not isinstance(calls, list):
                        raise ValueError("invalid tool response")
                    if len(calls) != 1 or queries >= MAX_QUERIES:
                        raise ValueError("tool budget exceeded")
                    call = calls[0]
                    if (call["type"] != "function" or not isinstance(call["id"], str)
                            or not call["id"] or call["function"]["name"] != "query_workouts"):
                        raise ValueError("unknown tool")
                    arguments = HistoryQuery.model_validate_json(call["function"]["arguments"])
                else:
                    answer = message["content"]
                    if (queries == 0 or choice.get("finish_reason", "stop") != "stop"
                            or not isinstance(answer, str) or not answer.strip()
                            or len(answer) > 16000):
                        raise ValueError("invalid analysis")
                    answer = answer.strip()
                    if pending_pages or clipped:
                        answer += (
                            "\n\nАнализ частичный: часть записей или подробностей "
                            "не вошла в выборку; показатели относятся к полученным данным."
                        )
                    return answer
            except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
                raise AIResponseError("AI returned an invalid analysis") from exc
            result = await query_history(arguments)
            scope = (arguments.start_date, arguments.end_date, arguments.station)
            pending_pages.discard((*scope, arguments.offset))
            if result.get("has_more"):
                pending_pages.add((*scope, result["next_offset"]))
            clipped = clipped or any(
                entry.get("details_truncated") for entry in result.get("entries", [])
            )
            queries += 1
            messages.append({"role": "assistant", "content": None, "tool_calls": calls})
            messages.append({
                "role": "tool", "tool_call_id": call["id"],
                "content": json.dumps(result, ensure_ascii=False, allow_nan=False),
            })

    async def transcribe(self, audio_bytes: bytes) -> str:
        """Convert a Telegram OGG recording to WAV, then transcribe Russian speech."""
        if not audio_bytes or len(audio_bytes) > MAX_VOICE_BYTES:
            raise VoiceError("Voice must be nonempty and at most 8 MiB")
        try:
            with tempfile.TemporaryDirectory(prefix="gym-voice-") as temp_dir:
                source = Path(temp_dir) / "voice.ogg"
                target = Path(temp_dir) / "voice.wav"
                source.write_bytes(audio_bytes)
                await self._convert(source, target)
                try:
                    with wave.open(str(target), "rb") as wav:
                        frames, rate = wav.getnframes(), wav.getframerate()
                        if rate != 16000 or not 0 < frames <= MAX_VOICE_SECONDS * rate:
                            raise VoiceError("Voice must be at most 90 seconds")
                    wav_bytes = target.read_bytes()
                except (OSError, EOFError, wave.Error) as exc:
                    raise VoiceError("Invalid converted audio") from exc
                response = await self._post(
                    self.settings.stt_base_url.rstrip("/") + "/audio/transcriptions",
                    self.settings.stt_api_key,
                    timeout=STT_TIMEOUT,
                    data={
                        "model": self.settings.stt_model,
                        "language": "ru",
                        "response_format": "json",
                    },
                    files={"file": ("voice.wav", wav_bytes, "audio/wav")},
                )
                try:
                    text = response.json()["text"]
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError("empty transcript")
                    return text.strip()
                except (ValueError, KeyError, TypeError) as exc:
                    raise VoiceError("STT returned an invalid transcript") from exc
        except VoiceError:
            raise
        except AIError as exc:
            raise VoiceError("Speech transcription request failed") from exc
        except OSError as exc:
            raise VoiceError("Voice processing failed") from exc

    async def _convert(self, source: Path, target: Path) -> None:
        try:
            process = await asyncio.create_subprocess_exec(
                getattr(self.settings, "ffmpeg_bin", "ffmpeg"),
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-filter_threads",
                "1",
                "-y",
                "-protocol_whitelist",
                "file,pipe",
                "-f",
                "ogg",
                "-threads",
                "1",
                "-i",
                str(source),
                "-map",
                "0:a:0",
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                "-threads",
                "1",
                "-t",
                "90.1",
                str(target),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except OSError as exc:
            raise VoiceError("FFmpeg could not be started") from exc
        try:
            await asyncio.wait_for(process.wait(), timeout=FFMPEG_TIMEOUT)
        except (TimeoutError, asyncio.CancelledError) as exc:
            if process.returncode is None:
                process.kill()
            await process.wait()
            if isinstance(exc, asyncio.CancelledError):
                raise
            raise VoiceError("FFmpeg conversion timed out") from exc
        if process.returncode != 0:
            raise VoiceError("FFmpeg could not decode the voice recording")
