import os
import re

import pytest

from colony.config import get_settings

REAL = re.compile(r"^(GROQ|GEMINI|GOOGLE|OPENROUTER)_API_KEY|^(LANGSMITH|LANGCHAIN)_")


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    """Tests never see real keys or tracing settings, and never call a provider."""
    for name in list(os.environ):
        if REAL.match(name):
            monkeypatch.delenv(name)
    monkeypatch.setenv("COLONY_ENV_PATH", str(tmp_path / "no.env"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
