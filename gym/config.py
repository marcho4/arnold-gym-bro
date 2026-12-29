import math
import os
from dataclasses import dataclass
from zoneinfo import ZoneInfo

from sqlalchemy.engine import URL

from .application.routing import MessageIntent

DEFAULT_LLM_MODEL = "openai/gpt-4.1-mini"
DEFAULT_JEV_MODEL = "typesafe/jev-1.14"
DEFAULT_PROGRAM_MODEL = "anthropic/claude-opus-5.5"
DEFAULT_PROGRAM_REASONING_EFFORT = "xhigh"
DEFAULT_HTTP_KEEPALIVE_EXPIRY = 120.0
LOCAL_STT_URL = "http://stt:8080/v1"  # the compose service
DISABLED_EFFORT_VALUES = frozenset({"none", "off", "false", "0"})
TRUE_BOOL_VALUES = frozenset({"1", "true", "yes", "on"})
FALSE_BOOL_VALUES = frozenset({"0", "false", "no", "off"})


@dataclass(frozen=True)
class ModelSpec:
    model: str
    reasoning_effort: str | None = None


def database_url() -> str:
    return URL.create(
        "postgresql+asyncpg",
        username=os.getenv("POSTGRES_USER", "gym"),
        password=os.getenv("POSTGRES_PASSWORD", "change-me"),
        host=os.getenv("POSTGRES_HOST", "db"),
        database=os.getenv("POSTGRES_DB", "gym"),
    ).render_as_string(hide_password=False)


def parse_ids(value: str) -> frozenset[int]:
    try:
        ids = frozenset(int(part) for part in value.replace(",", " ").split())
    except ValueError:
        raise ValueError("ADMIN_IDS — числовые Telegram ID через запятую") from None
    if any(i <= 0 for i in ids):
        raise ValueError("ADMIN_IDS — числовые Telegram ID через запятую")
    return ids


def parse_reasoning_effort(
    value: str | None, *, default: str | None = DEFAULT_PROGRAM_REASONING_EFFORT
) -> str | None:
    cleaned = (value or "").strip()
    if not cleaned:
        return default
    lowered = cleaned.lower()
    if lowered in DISABLED_EFFORT_VALUES:
        return None
    if lowered == "disable":
        return "disable"
    return cleaned


def parse_bool(value: str | None, *, default: bool, name: str | None = None) -> bool:
    cleaned = (value or "").strip().lower()
    if not cleaned:
        return default
    if cleaned in TRUE_BOOL_VALUES:
        return True
    if cleaned in FALSE_BOOL_VALUES:
        return False
    if name:
        raise ValueError(f"{name} должен быть true/false (1/0, yes/no, on/off)")
    raise ValueError("Булево значение должно быть true/false (1/0, yes/no, on/off)")


def parse_positive_float(
    value: str | None, *, default: float, name: str | None = None
) -> float:
    cleaned = (value or "").strip()
    if not cleaned:
        return default
    try:
        parsed = float(cleaned)
    except ValueError:
        parsed = math.nan
    if not math.isfinite(parsed) or parsed <= 0:
        if name:
            raise ValueError(f"{name} должен быть положительным числом")
        raise ValueError("Значение должно быть положительным числом")
    return parsed


def parse_intent_models(value: str | None) -> tuple[tuple[MessageIntent, ModelSpec], ...]:
    cleaned = (value or "").strip()
    if not cleaned:
        return ()
    parsed: dict[MessageIntent, ModelSpec] = {}
    for raw_item in cleaned.replace(";", ",").split(","):
        item = raw_item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(
                f"INTENT_MODELS: ожидается формат intent=model[@effort], получено «{item}»"
            )
        raw_intent, raw_spec = item.split("=", 1)
        intent_key = raw_intent.strip().lower()
        try:
            intent = MessageIntent(intent_key)
        except ValueError:
            valid = ", ".join(member.value for member in MessageIntent)
            raise ValueError(
                f"INTENT_MODELS: неизвестный интент «{raw_intent.strip()}» (допустимы: {valid})"
            ) from None
        spec_text = raw_spec.strip()
        if "@" in spec_text:
            raw_model, raw_effort = spec_text.rsplit("@", 1)
            effort = parse_reasoning_effort(raw_effort, default=None)
        else:
            raw_model, effort = spec_text, None
        model = raw_model.strip()
        if not model or any(ch.isspace() for ch in model):
            raise ValueError(
                f"INTENT_MODELS: укажите корректную модель для интента «{intent.value}»"
            )
        parsed[intent] = ModelSpec(model=model, reasoning_effort=effort)
    return tuple(parsed.items())


def _env_str(name: str, default: str) -> str:
    return (os.getenv(name) or "").strip() or default


@dataclass(frozen=True)
class Settings:
    telegram_token: str
    timezone: ZoneInfo
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    stt_base_url: str
    stt_api_key: str
    stt_model: str
    admin_ids: frozenset[int] = frozenset()
    jev_model: str = DEFAULT_JEV_MODEL
    program_model: str = DEFAULT_PROGRAM_MODEL
    program_reasoning_effort: str | None = DEFAULT_PROGRAM_REASONING_EFFORT
    interpreter_model: str = ""
    interpreter_reasoning_effort: str | None = None
    fast_interpreter_model: str = ""
    fast_interpreter_reasoning_effort: str | None = None
    coach_model: str = ""
    coach_reasoning_effort: str | None = None
    fast_coach_model: str = ""
    fast_coach_reasoning_effort: str | None = None
    intent_models: tuple[tuple[MessageIntent, ModelSpec], ...] = ()
    stream_coach: bool = True
    fast_path_enabled: bool = True
    speculative_journal: bool = False
    concurrent_updates: bool = False
    http_keepalive_expiry: float = DEFAULT_HTTP_KEEPALIVE_EXPIRY

    @property
    def resolved_interpreter_model(self) -> str:
        return self.interpreter_model or self.llm_model

    @property
    def resolved_fast_interpreter_model(self) -> str:
        return self.fast_interpreter_model or self.resolved_interpreter_model

    @property
    def resolved_coach_model(self) -> str:
        return self.coach_model or self.llm_model

    @property
    def resolved_fast_coach_model(self) -> str:
        return self.fast_coach_model or self.resolved_coach_model

    def interpreter_spec(self) -> ModelSpec:
        return ModelSpec(self.resolved_interpreter_model, self.interpreter_reasoning_effort)

    def fast_interpreter_spec(self) -> ModelSpec:
        return ModelSpec(
            self.resolved_fast_interpreter_model, self.fast_interpreter_reasoning_effort
        )

    def coach_spec(self) -> ModelSpec:
        return ModelSpec(self.resolved_coach_model, self.coach_reasoning_effort)

    def fast_coach_spec(self) -> ModelSpec:
        return ModelSpec(self.resolved_fast_coach_model, self.fast_coach_reasoning_effort)

    def intent_model_map(self) -> dict[MessageIntent, ModelSpec]:
        return dict(self.intent_models)

    @classmethod
    def load(cls):
        url = os.getenv("LLM_BASE_URL") or "https://openrouter.ai/api/v1"
        key = os.getenv("LLM_API_KEY", "")
        backend = os.getenv("STT_BACKEND") or "local"
        if backend == "local":
            stt_url, stt_key, stt_model = LOCAL_STT_URL, "", "gigaam-v3-e2e-ctc"
        elif backend == "api":
            stt_url = os.getenv("STT_BASE_URL") or url
            stt_key = os.getenv("STT_API_KEY") or key
            stt_model = os.getenv("STT_MODEL") or "openai/whisper-large-v3"
        else:
            raise ValueError("STT_BACKEND должен быть local или api")

        llm_model = _env_str("LLM_MODEL", DEFAULT_LLM_MODEL)
        interpreter_model = _env_str("INTERPRETER_MODEL", llm_model)
        interpreter_reasoning_effort = parse_reasoning_effort(
            os.getenv("INTERPRETER_REASONING_EFFORT"), default=None
        )
        fast_interpreter_model = _env_str("FAST_INTERPRETER_MODEL", interpreter_model)
        fast_interpreter_reasoning_effort = parse_reasoning_effort(
            os.getenv("FAST_INTERPRETER_REASONING_EFFORT"),
            default=interpreter_reasoning_effort,
        )
        coach_model = _env_str("COACH_MODEL", llm_model)
        coach_reasoning_effort = parse_reasoning_effort(
            os.getenv("COACH_REASONING_EFFORT"), default=None
        )
        fast_coach_model = _env_str("FAST_COACH_MODEL", coach_model)
        fast_coach_reasoning_effort = parse_reasoning_effort(
            os.getenv("FAST_COACH_REASONING_EFFORT"),
            default=coach_reasoning_effort,
        )

        return cls(
            telegram_token=os.getenv("TELEGRAM_BOT_TOKEN", ""),
            timezone=ZoneInfo(os.getenv("APP_TIMEZONE") or "Europe/Moscow"),
            llm_base_url=url,
            llm_api_key=key,
            llm_model=llm_model,
            stt_base_url=stt_url,
            stt_api_key=stt_key,
            stt_model=stt_model,
            admin_ids=parse_ids(os.getenv("ADMIN_IDS", "")),
            jev_model=_env_str("JEV_MODEL", DEFAULT_JEV_MODEL),
            program_model=_env_str("PROGRAM_MODEL", DEFAULT_PROGRAM_MODEL),
            program_reasoning_effort=parse_reasoning_effort(os.getenv("PROGRAM_REASONING_EFFORT")),
            interpreter_model=interpreter_model,
            interpreter_reasoning_effort=interpreter_reasoning_effort,
            fast_interpreter_model=fast_interpreter_model,
            fast_interpreter_reasoning_effort=fast_interpreter_reasoning_effort,
            coach_model=coach_model,
            coach_reasoning_effort=coach_reasoning_effort,
            fast_coach_model=fast_coach_model,
            fast_coach_reasoning_effort=fast_coach_reasoning_effort,
            intent_models=parse_intent_models(os.getenv("INTENT_MODELS")),
            stream_coach=parse_bool(os.getenv("STREAM_COACH"), default=True, name="STREAM_COACH"),
            fast_path_enabled=parse_bool(
                os.getenv("FAST_PATH_ENABLED"), default=True, name="FAST_PATH_ENABLED"
            ),
            speculative_journal=parse_bool(
                os.getenv("SPECULATIVE_JOURNAL"), default=False, name="SPECULATIVE_JOURNAL"
            ),
            concurrent_updates=parse_bool(
                os.getenv("CONCURRENT_UPDATES"), default=False, name="CONCURRENT_UPDATES"
            ),
            http_keepalive_expiry=parse_positive_float(
                os.getenv("HTTP_KEEPALIVE_EXPIRY"),
                default=DEFAULT_HTTP_KEEPALIVE_EXPIRY,
                name="HTTP_KEEPALIVE_EXPIRY",
            ),
        )
