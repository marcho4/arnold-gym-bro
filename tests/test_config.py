import pytest
from sqlalchemy.engine import make_url

from gym.config import Settings, database_url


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
