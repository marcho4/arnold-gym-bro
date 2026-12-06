from sqlalchemy.engine import make_url

from gym.config import Settings, database_url


def test_stt_inherits_url_and_key_independently(monkeypatch):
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


def test_database_url_escapes_password(monkeypatch):
    password = "test#%@:?"
    monkeypatch.setenv("POSTGRES_PASSWORD", password)
    assert make_url(database_url()).password == password
