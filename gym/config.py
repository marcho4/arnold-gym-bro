import os
from dataclasses import dataclass
from zoneinfo import ZoneInfo

from sqlalchemy.engine import URL

DEFAULT_JEV_MODEL = "typesafe/jev-1.14"
DEFAULT_PROGRAM_MODEL = "anthropic/claude-opus-5.5"
DEFAULT_PROGRAM_REASONING_EFFORT = "xhigh"
DISABLED_EFFORT_VALUES = frozenset({"none", "off", "false", "0"})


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


def parse_reasoning_effort(value: str | None) -> str | None:
    cleaned = (value or "").strip()
    if not cleaned:
        return DEFAULT_PROGRAM_REASONING_EFFORT
    if cleaned.lower() in DISABLED_EFFORT_VALUES:
        return None
    return cleaned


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

    @classmethod
    def load(cls):
        url = os.getenv("LLM_BASE_URL") or "https://openrouter.ai/api/v1"
        key = os.getenv("LLM_API_KEY", "")
        backend = os.getenv("STT_BACKEND") or "local"
        if backend == "local":
            stt_url, stt_key, stt_model = "http://stt:8080/v1", "", "gigaam-v3-e2e-ctc"
        elif backend == "api":
            stt_url = os.getenv("STT_BASE_URL") or url
            stt_key = os.getenv("STT_API_KEY") or key
            stt_model = os.getenv("STT_MODEL") or "openai/whisper-large-v3"
        else:
            raise ValueError("STT_BACKEND должен быть local или api")
        return cls(
            telegram_token=os.getenv("TELEGRAM_BOT_TOKEN", ""),
            timezone=ZoneInfo(os.getenv("APP_TIMEZONE") or "Europe/Moscow"),
            llm_base_url=url,
            llm_api_key=key,
            llm_model=os.getenv("LLM_MODEL") or "openai/gpt-4.1-mini",
            stt_base_url=stt_url,
            stt_api_key=stt_key,
            stt_model=stt_model,
            admin_ids=parse_ids(os.getenv("ADMIN_IDS", "")),
            jev_model=os.getenv("JEV_MODEL") or DEFAULT_JEV_MODEL,
            program_model=os.getenv("PROGRAM_MODEL") or DEFAULT_PROGRAM_MODEL,
            program_reasoning_effort=parse_reasoning_effort(os.getenv("PROGRAM_REASONING_EFFORT")),
        )
