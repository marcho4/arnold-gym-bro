import logging
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy.engine import make_url

import gym.app as app_module
from gym.application.routing import MessageIntent
from gym.config import (
    DEFAULT_HTTP_KEEPALIVE_EXPIRY,
    ModelSpec,
    Settings,
    database_url,
    parse_bool,
    parse_intent_models,
    parse_reasoning_effort,
)


@pytest.mark.parametrize("backend", ["local", ""])
def test_local_stt_is_independent_of_api_settings(monkeypatch, backend):
    monkeypatch.setenv("STT_BACKEND", backend)
    monkeypatch.setenv("LLM_API_KEY", "llm-secret")
    monkeypatch.setenv("STT_BASE_URL", "https://api.test/v1")
    monkeypatch.setenv("STT_API_KEY", "stt-secret")
    monkeypatch.setenv("STT_MODEL", "remote-model")
    settings = Settings.load()
    assert settings.stt_base_url == "http://stt:8080/v1"
    assert settings.stt_api_key == ""
    assert settings.stt_model == "gigaam-v3-e2e-ctc"


def test_unknown_stt_backend(monkeypatch):
    monkeypatch.setenv("STT_BACKEND", "automatic")
    with pytest.raises(ValueError, match="STT_BACKEND"):
        Settings.load()


def test_stt_inherits_url_and_key_independently(monkeypatch):
    monkeypatch.setenv("STT_BACKEND", "api")
    monkeypatch.setenv("LLM_BASE_URL", "https://gateway.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "example")
    monkeypatch.setenv("STT_API_KEY", "")
    monkeypatch.setenv("STT_BASE_URL", "")
    settings = Settings.load()
    assert settings.stt_base_url == settings.llm_base_url
    assert settings.stt_api_key == "example"
    monkeypatch.setenv("STT_API_KEY", "second")
    settings = Settings.load()
    assert settings.stt_base_url == settings.llm_base_url
    assert settings.stt_api_key == "second"
    monkeypatch.setenv("STT_BASE_URL", "https://speech.test/v1")
    monkeypatch.setenv("STT_MODEL", "remote-model")
    settings = Settings.load()
    assert settings.stt_base_url == "https://speech.test/v1"
    assert settings.stt_model == "remote-model"


def test_database_url_escapes_password(monkeypatch):
    password = "test#%@:?"
    monkeypatch.setenv("POSTGRES_PASSWORD", password)
    assert make_url(database_url()).password == password


def test_admin_ids(monkeypatch):
    monkeypatch.setenv("ADMIN_IDS", "")
    assert Settings.load().admin_ids == frozenset()
    monkeypatch.setenv("ADMIN_IDS", " 123, 456 789 ")
    assert Settings.load().admin_ids == {123, 456, 789}
    monkeypatch.setenv("ADMIN_IDS", "@vasya")
    with pytest.raises(ValueError, match="ADMIN_IDS"):
        Settings.load()


def test_jev_model_defaults_and_overrides(monkeypatch):
    monkeypatch.delenv("JEV_MODEL", raising=False)
    assert Settings.load().jev_model == "typesafe/jev-1.14"
    monkeypatch.setenv("JEV_MODEL", "")
    assert Settings.load().jev_model == "typesafe/jev-1.14"
    monkeypatch.setenv("JEV_MODEL", "typesafe/jev-1.13")
    assert Settings.load().jev_model == "typesafe/jev-1.13"


def test_program_reasoning_effort_defaults_overrides_and_disable(monkeypatch):
    monkeypatch.delenv("PROGRAM_REASONING_EFFORT", raising=False)
    assert Settings.load().program_reasoning_effort == "xhigh"
    monkeypatch.setenv("PROGRAM_REASONING_EFFORT", "")
    assert Settings.load().program_reasoning_effort == "xhigh"
    monkeypatch.setenv("PROGRAM_REASONING_EFFORT", "   ")
    assert Settings.load().program_reasoning_effort == "xhigh"
    monkeypatch.setenv("PROGRAM_REASONING_EFFORT", " high ")
    assert Settings.load().program_reasoning_effort == "high"
    for disabled in ("none", "NONE", "off", "Off", "false", "False", "0", " none "):
        monkeypatch.setenv("PROGRAM_REASONING_EFFORT", disabled)
        assert Settings.load().program_reasoning_effort is None


def test_parse_reasoning_effort_variants():
    assert parse_reasoning_effort(None) == "xhigh"
    assert parse_reasoning_effort("", default=None) is None
    assert parse_reasoning_effort("   ", default="low") == "low"
    assert parse_reasoning_effort("minimal", default=None) == "minimal"
    assert parse_reasoning_effort(" low ", default=None) == "low"
    assert parse_reasoning_effort("medium", default=None) == "medium"
    assert parse_reasoning_effort("disable", default=None) == "disable"
    assert parse_reasoning_effort(" DISABLE ", default="low") == "disable"
    for omitted in ("none", "NONE", "off", "Off", "false", "0"):
        assert parse_reasoning_effort(omitted, default="low") is None


def test_multi_model_fallback_chain(monkeypatch):
    for var in (
        "LLM_MODEL",
        "INTERPRETER_MODEL",
        "INTERPRETER_REASONING_EFFORT",
        "FAST_INTERPRETER_MODEL",
        "FAST_INTERPRETER_REASONING_EFFORT",
        "COACH_MODEL",
        "COACH_REASONING_EFFORT",
        "FAST_COACH_MODEL",
        "FAST_COACH_REASONING_EFFORT",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("LLM_MODEL", "base/model")
    s = Settings.load()
    assert s.interpreter_spec() == ModelSpec("base/model", None)
    assert s.fast_interpreter_spec() == ModelSpec("base/model", None)
    assert s.coach_spec() == ModelSpec("base/model", None)
    assert s.fast_coach_spec() == ModelSpec("base/model", None)

    # Setting INTERPRETER_MODEL / COACH_MODEL propagates to fast slots, including effort
    monkeypatch.setenv("INTERPRETER_MODEL", "interp/model")
    monkeypatch.setenv("INTERPRETER_REASONING_EFFORT", "low")
    monkeypatch.setenv("COACH_MODEL", "coach/model")
    monkeypatch.setenv("COACH_REASONING_EFFORT", "medium")
    s = Settings.load()
    assert s.interpreter_spec() == ModelSpec("interp/model", "low")
    assert s.fast_interpreter_spec() == ModelSpec("interp/model", "low")
    assert s.coach_spec() == ModelSpec("coach/model", "medium")
    assert s.fast_coach_spec() == ModelSpec("coach/model", "medium")

    # Fast slots can override both model and effort independently (including disable / none)
    monkeypatch.setenv("FAST_INTERPRETER_MODEL", "fast-interp/model")
    monkeypatch.setenv("FAST_INTERPRETER_REASONING_EFFORT", "disable")
    monkeypatch.setenv("FAST_COACH_MODEL", "fast-coach/model")
    monkeypatch.setenv("FAST_COACH_REASONING_EFFORT", "none")
    s = Settings.load()
    assert s.interpreter_spec() == ModelSpec("interp/model", "low")
    assert s.fast_interpreter_spec() == ModelSpec("fast-interp/model", "disable")
    assert s.coach_spec() == ModelSpec("coach/model", "medium")
    assert s.fast_coach_spec() == ModelSpec("fast-coach/model", None)


def test_parse_intent_models_and_env_loading(monkeypatch):
    assert parse_intent_models(None) == ()
    assert parse_intent_models("") == ()
    assert parse_intent_models("  ; , ") == ()

    raw = (
        "journal_add=google/gemini-2.5-flash-lite@disable, "
        "coach_progress=anthropic/claude-sonnet-4.5@medium; "
        "journal_rename=openai/gpt-4.1-mini@none, "
        "coach_general=openai/gpt-4.1-mini"
    )
    parsed = parse_intent_models(raw)
    assert parsed == (
        (MessageIntent.JOURNAL_ADD, ModelSpec("google/gemini-2.5-flash-lite", "disable")),
        (MessageIntent.COACH_PROGRESS, ModelSpec("anthropic/claude-sonnet-4.5", "medium")),
        (MessageIntent.JOURNAL_RENAME, ModelSpec("openai/gpt-4.1-mini", None)),
        (MessageIntent.COACH_GENERAL, ModelSpec("openai/gpt-4.1-mini", None)),
    )

    monkeypatch.setenv("INTENT_MODELS", raw)
    settings = Settings.load()
    assert settings.intent_models == parsed
    assert settings.intent_model_map() == {
        MessageIntent.JOURNAL_ADD: ModelSpec("google/gemini-2.5-flash-lite", "disable"),
        MessageIntent.COACH_PROGRESS: ModelSpec("anthropic/claude-sonnet-4.5", "medium"),
        MessageIntent.JOURNAL_RENAME: ModelSpec("openai/gpt-4.1-mini", None),
        MessageIntent.COACH_GENERAL: ModelSpec("openai/gpt-4.1-mini", None),
    }
    # Settings stays frozen and hashable even with intent overrides populated
    assert isinstance(hash(settings), int)


@pytest.mark.parametrize(
    "bad_value",
    [
        "journal_add",
        "not_a_real_intent=openai/gpt-4.1-mini",
        "journal_add=",
        "journal_add=   ",
        "journal_add=@low",
        "journal_add=model one",
    ],
)
def test_parse_intent_models_rejects_invalid_entries(monkeypatch, bad_value):
    with pytest.raises(ValueError, match="INTENT_MODELS"):
        parse_intent_models(bad_value)
    monkeypatch.setenv("INTENT_MODELS", bad_value)
    with pytest.raises(ValueError, match="INTENT_MODELS"):
        Settings.load()


def test_parse_bool_and_feature_flags(monkeypatch):
    for var in (
        "STREAM_COACH",
        "FAST_PATH_ENABLED",
        "SPECULATIVE_JOURNAL",
        "CONCURRENT_UPDATES",
        "HTTP_KEEPALIVE_EXPIRY",
    ):
        monkeypatch.delenv(var, raising=False)

    defaults = Settings.load()
    assert defaults.stream_coach is True
    assert defaults.fast_path_enabled is True
    assert defaults.speculative_journal is False
    assert defaults.concurrent_updates is False
    assert defaults.http_keepalive_expiry == DEFAULT_HTTP_KEEPALIVE_EXPIRY

    for truthy in ("1", "true", "TRUE", "yes", "Yes", "on", " ON "):
        assert parse_bool(truthy, default=False) is True
    for falsy in ("0", "false", "FALSE", "no", "No", "off", " Off "):
        assert parse_bool(falsy, default=True) is False
    assert parse_bool(None, default=True) is True
    assert parse_bool("   ", default=False) is False

    monkeypatch.setenv("STREAM_COACH", "false")
    monkeypatch.setenv("FAST_PATH_ENABLED", "0")
    monkeypatch.setenv("SPECULATIVE_JOURNAL", "yes")
    monkeypatch.setenv("CONCURRENT_UPDATES", "1")
    monkeypatch.setenv("HTTP_KEEPALIVE_EXPIRY", "180.5")
    overridden = Settings.load()
    assert overridden.stream_coach is False
    assert overridden.fast_path_enabled is False
    assert overridden.speculative_journal is True
    assert overridden.concurrent_updates is True
    assert overridden.http_keepalive_expiry == 180.5

    for flag in ("STREAM_COACH", "FAST_PATH_ENABLED", "SPECULATIVE_JOURNAL", "CONCURRENT_UPDATES"):
        monkeypatch.setenv(flag, "maybe")
        with pytest.raises(ValueError, match=flag):
            Settings.load()
        monkeypatch.delenv(flag)

    for bad_float in ("0", "-10", "abc", "nan", "inf"):
        monkeypatch.setenv("HTTP_KEEPALIVE_EXPIRY", bad_float)
        with pytest.raises(ValueError, match="HTTP_KEEPALIVE_EXPIRY"):
            Settings.load()


def test_settings_direct_instantiation_backward_compatibility():
    s = Settings(
        telegram_token="123456:token",
        timezone=ZoneInfo("Europe/Moscow"),
        llm_base_url="http://llm/v1",
        llm_api_key="test-key",
        llm_model="test/model",
        stt_base_url="http://stt/v1",
        stt_api_key="",
        stt_model="test/stt",
    )
    assert s.resolved_interpreter_model == "test/model"
    assert s.resolved_fast_interpreter_model == "test/model"
    assert s.resolved_coach_model == "test/model"
    assert s.resolved_fast_coach_model == "test/model"
    assert s.interpreter_spec() == ModelSpec("test/model", None)
    assert s.fast_interpreter_spec() == ModelSpec("test/model", None)
    assert s.coach_spec() == ModelSpec("test/model", None)
    assert s.fast_coach_spec() == ModelSpec("test/model", None)
    assert s.intent_model_map() == {}
    assert s.stream_coach is True
    assert s.fast_path_enabled is True
    assert s.speculative_journal is False
    assert s.concurrent_updates is False
    assert s.http_keepalive_expiry == DEFAULT_HTTP_KEEPALIVE_EXPIRY
    assert isinstance(hash(s), int)

    s_interp = Settings(
        telegram_token="123456:token",
        timezone=ZoneInfo("Europe/Moscow"),
        llm_base_url="http://llm/v1",
        llm_api_key="test-key",
        llm_model="base/model",
        stt_base_url="http://stt/v1",
        stt_api_key="",
        stt_model="test/stt",
        interpreter_model="interp/model",
        coach_model="coach/model",
    )
    assert s_interp.resolved_interpreter_model == "interp/model"
    assert s_interp.resolved_fast_interpreter_model == "interp/model"
    assert s_interp.resolved_coach_model == "coach/model"
    assert s_interp.resolved_fast_coach_model == "coach/model"


async def test_app_run_wires_deduplicated_clients_flags_and_keepalive(monkeypatch, caplog):
    created_limits = []
    created_completions = []
    captured = {}

    class FakeHttpClient:
        def __init__(self, *, limits=None):
            created_limits.append(limits)

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class FakeBot:
        def __init__(self, token):
            captured["bot_token"] = token
            self.session = SimpleNamespace(middleware=lambda middleware: None)

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class FakeEngine:
        async def dispose(self):
            captured["disposed"] = True

    class FakeChatCompletions:
        def __init__(self, client, base_url, api_key, model, *, timeout=None, reasoning_effort=None):
            self.client = client
            self.base_url = base_url
            self.api_key = api_key
            self.model = model
            self.timeout = timeout
            self.reasoning_effort = reasoning_effort
            created_completions.append(self)

    class FakeInterpreter:
        def __init__(self, completions, *, fast_completions=None, intent_completions=None):
            captured["interpreter"] = (completions, fast_completions, intent_completions)

    class FakeCoach:
        def __init__(self, completions, *, fast_completions=None, intent_completions=None):
            captured["coach"] = (completions, fast_completions, intent_completions)

    class FakeCoachService:
        def __init__(self, uow, coach, zone):
            captured["coach_service_zone"] = zone

    class FakeChatService:
        def __init__(
            self, uow, interpreter, journal, coach, classifier, *, fast_path, speculative_journal
        ):
            captured["chat_flags"] = (fast_path, speculative_journal)

    class FakeProgramService:
        def __init__(self, uow, writer):
            captured["program_writer"] = writer

        async def recover(self):
            captured["recovered"] = True

    class FakeDispatcher:
        def __init__(self):
            self._shutdown_cb = None

        def shutdown(self):
            def decorator(fn):
                self._shutdown_cb = fn
                return fn

            return decorator

        async def start_polling(self, bot, **kwargs):
            captured["polling_kwargs"] = kwargs

    def fake_build_dispatcher(**kwargs):
        captured["dispatcher_kwargs"] = kwargs
        return FakeDispatcher()

    async def fake_publish_commands(bot, admin_ids):
        captured["published_admins"] = admin_ids

    monkeypatch.setattr(app_module, "create_async_engine", lambda *a, **kw: FakeEngine())
    monkeypatch.setattr(app_module, "async_sessionmaker", lambda *a, **kw: object())
    monkeypatch.setattr(app_module.httpx, "AsyncClient", FakeHttpClient)
    monkeypatch.setattr(app_module, "ChatCompletions", FakeChatCompletions)
    monkeypatch.setattr(app_module, "LlmInterpreter", FakeInterpreter)
    monkeypatch.setattr(app_module, "LlmCoach", FakeCoach)
    monkeypatch.setattr(app_module, "CoachService", FakeCoachService)
    monkeypatch.setattr(app_module, "ChatService", FakeChatService)
    monkeypatch.setattr(app_module, "ProgramService", FakeProgramService)
    monkeypatch.setattr(app_module, "build_dispatcher", fake_build_dispatcher)
    monkeypatch.setattr(app_module, "publish_commands", fake_publish_commands)

    settings = Settings(
        telegram_token="999:SECRET_BOT_TOKEN",
        timezone=ZoneInfo("Europe/Moscow"),
        llm_base_url="http://llm/v1",
        llm_api_key="SECRET_API_KEY",
        llm_model="base/model",
        stt_base_url="http://stt/v1",
        stt_api_key="",
        stt_model="test/stt",
        interpreter_model="interp/model",
        interpreter_reasoning_effort="low",
        fast_interpreter_model="fast/model",
        fast_interpreter_reasoning_effort="disable",
        coach_model="interp/model",
        coach_reasoning_effort="low",  # identical to interpreter_spec -> deduplicated!
        fast_coach_model="fast/model",
        fast_coach_reasoning_effort="disable",  # identical to fast_interpreter_spec -> deduplicated!
        intent_models=(
            (MessageIntent.JOURNAL_ADD, ModelSpec("fast/model", "disable")),  # deduplicated!
            (MessageIntent.MIXED, ModelSpec("mixed/model", "medium")),
            (MessageIntent.COACH_PROGRESS, ModelSpec("progress/model", "high")),
            (MessageIntent.JOURNAL_UNDO, ModelSpec("ignored/model", None)),
        ),
        stream_coach=False,
        fast_path_enabled=False,
        speculative_journal=True,
        concurrent_updates=True,
        http_keepalive_expiry=150.0,
    )

    with caplog.at_level(logging.INFO, logger="gym.app"):
        await app_module.run(settings, bot_class=FakeBot)

    # Warm keep-alive pool limits
    assert len(created_limits) == 1
    assert created_limits[0].max_connections == 20
    assert created_limits[0].max_keepalive_connections == 10
    assert created_limits[0].keepalive_expiry == 150.0

    # Deduplication across identical ModelSpecs + filtering of intent overrides
    interp_base, interp_fast, interp_intents = captured["interpreter"]
    coach_base, coach_fast, coach_intents = captured["coach"]
    assert interp_base is coach_base
    assert interp_fast is coach_fast
    assert interp_intents[MessageIntent.JOURNAL_ADD] is interp_fast
    assert set(interp_intents) == {MessageIntent.JOURNAL_ADD, MessageIntent.MIXED}
    assert interp_intents[MessageIntent.MIXED].model == "mixed/model"
    assert interp_intents[MessageIntent.MIXED].reasoning_effort == "medium"
    assert set(coach_intents) == {MessageIntent.COACH_PROGRESS}
    assert coach_intents[MessageIntent.COACH_PROGRESS].model == "progress/model"
    assert coach_intents[MessageIntent.COACH_PROGRESS].reasoning_effort == "high"
    # 4 deduplicated chat clients (interp/coach base, fast, mixed, progress) + program + hype
    assert len(created_completions) == 6
    assert created_completions[-1].model == "fast/model"
    assert created_completions[-1].reasoning_effort == "disable"
    assert "shares" in captured["dispatcher_kwargs"]

    # Feature flags & polling config wired cleanly
    assert captured["chat_flags"] == (False, True)
    assert captured["dispatcher_kwargs"]["stream_coach"] is False
    assert captured["polling_kwargs"]["handle_as_tasks"] is True
    assert captured["coach_service_zone"] == ZoneInfo("Europe/Moscow")
    assert captured["recovered"] is True
    assert captured["disposed"] is True

    # Startup log contains routing info and NEVER leaks secrets
    configured_logs = [r.getMessage() for r in caplog.records if "bot_configured" in r.getMessage()]
    assert len(configured_logs) == 1
    summary = configured_logs[0]
    assert "interp=interp/model@low" in summary
    assert "fast_interp=fast/model@disable" in summary
    assert "coach=interp/model@low" in summary
    assert "fast_coach=fast/model@disable" in summary
    assert "stream=False" in summary
    assert "fast_path=False" in summary
    assert "speculative=True" in summary
    assert "SECRET_BOT_TOKEN" not in summary
    assert "SECRET_API_KEY" not in summary
