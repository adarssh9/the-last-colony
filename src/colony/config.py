"""Runtime settings, read from environment variables or a local `.env` file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All knobs in one place. Every field can be overridden with `COLONY_<NAME>`."""

    model_config = SettingsConfigDict(
        env_prefix="COLONY_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Provider keys. Read without the COLONY_ prefix so the usual names work.
    groq_api_key: SecretStr | None = Field(default=None, validation_alias="GROQ_API_KEY")
    google_api_key: SecretStr | None = Field(default=None, validation_alias="GOOGLE_API_KEY")
    openrouter_api_key: SecretStr | None = Field(
        default=None, validation_alias="OPENROUTER_API_KEY"
    )

    # Model routing. Format is "<provider>:<model id>". Model ids change often,
    # so check your provider's model list and override these in `.env`.
    fast_model: str = "groq:openai/gpt-oss-20b"
    deep_model: str = "google_genai:gemini-2.5-flash-lite"
    fallback_model: str = "openrouter:openai/gpt-oss-20b:free"
    child_model: str = "groq:openai/gpt-oss-20b"
    temperature: float = 0.8
    requests_per_second: float = 0.4

    # Simulation.
    seed: int = 214
    data_dir: Path = Path("runs")
    daily_token_budget: int = 180_000

    def available_providers(self) -> set[str]:
        """Providers that have a key configured."""
        found = set()
        if self.groq_api_key:
            found.add("groq")
        if self.google_api_key:
            found.add("google_genai")
        if self.openrouter_api_key:
            found.add("openrouter")
        return found


@lru_cache
def get_settings() -> Settings:
    return Settings()
