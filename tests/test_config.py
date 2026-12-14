import os

from colony.config import Settings


def test_settings_load_without_any_keys():
    settings = Settings(_env_file=None)
    assert settings.available_providers() == set()
    assert settings.seed == 214


def test_keys_are_secret(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    settings = Settings(_env_file=None)
    assert settings.available_providers() == {"groq"}
    assert "gsk_test" not in repr(settings)


def test_every_key_joins_its_pool(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "GROQ_API_KEY=g1\nGROQ_API_KEY_2=g2\nGROQ_API_KEY_3=g3\n"
        "GEMINI_API_KEY=m1\nGEMINI_API_KEY_2=m2\nOPENROUTER_API_KEY=o1\n"
        "LANGSMITH_PROJECT=colony\n"
    )
    monkeypatch.setenv("GROQ_API_KEYS", "g2, g4")  # duplicates are dropped
    s = Settings(_env_file=None, env_path=env)
    assert s.key_counts() == {"groq": 4, "google_genai": 2, "openrouter": 1}
    assert [k.get_secret_value() for k in s.keys("groq")] == ["g1", "g2", "g3", "g4"]
    assert s.sol_token_budget == 7 * s.tokens_per_key_per_sol
    assert s.export_tracing() == ["LANGSMITH_PROJECT"]
    os.environ.pop("LANGSMITH_PROJECT", None)
