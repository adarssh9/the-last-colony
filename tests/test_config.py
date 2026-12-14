from colony.config import Settings


def test_settings_load_without_any_keys(monkeypatch):
    for name in ("GROQ_API_KEY", "GOOGLE_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings(_env_file=None)
    assert settings.available_providers() == set()
    assert settings.seed == 214


def test_keys_are_secret(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    settings = Settings(_env_file=None)
    assert settings.available_providers() == {"groq"}
    assert "gsk_test" not in repr(settings)
