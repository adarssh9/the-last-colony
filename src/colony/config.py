"""Runtime settings, read from environment variables or a local `.env` file.

Provider keys are collected into pools: every variable that looks like
`GROQ_API_KEY`, `GROQ_API_KEY_2`, `GROQ_API_KEYS=a,b`, `GEMINI_API_KEY_3`,
`GOOGLE_API_KEY` or `OPENROUTER_API_KEY` adds a key. Keys from different
organizations or projects carry separate quotas, so the router spreads work
across all of them.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

from dotenv import dotenv_values
from pydantic import Field, PrivateAttr, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

KEY_PATTERNS: dict[str, re.Pattern[str]] = {
    "groq": re.compile(r"^GROQ_API_KEY(?:S|_?\d+)?$"),
    "google_genai": re.compile(r"^(?:GEMINI|GOOGLE)_API_KEY(?:S|_?\d+)?$"),
    "openrouter": re.compile(r"^OPENROUTER_API_KEY(?:S|_?\d+)?$"),
}
TRACING_VARS = re.compile(r"^(LANGSMITH|LANGCHAIN)_[A-Z_]+$")


def _natural(name: str) -> tuple[str, int, int]:
    """KEY first, then KEY_2, KEY_3 ... in numeric order, then a KEYS list."""
    family = name.split("_API_")[0]
    if name.endswith("KEYS"):
        return (family, 2, 0)
    m = re.search(r"_?(\d+)$", name)
    return (family, 1, int(m.group(1))) if m else (family, 0, 0)


class Settings(BaseSettings):
    """All knobs in one place. Every field can be overridden with `COLONY_<NAME>`."""

    model_config = SettingsConfigDict(
        env_prefix="COLONY_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Where to look for provider keys besides the process environment.
    env_path: Path | None = Path(".env")

    # Model routing. Format is "<provider>:<model id>". Model ids change often,
    # so check your provider's model list and override these in `.env`.
    fast_model: str = "groq:openai/gpt-oss-20b"
    deep_model: str = "google_genai:gemini-3.5-flash-lite"
    fallback_model: str = "openrouter:nvidia/nemotron-3.5-super-vl:free"
    child_model: str = "groq:openai/gpt-oss-20b"
    temperature: float = 0.8

    # Requests per second allowed per key (each key is its own org or project).
    rps: dict[str, float] = Field(
        default_factory=lambda: {"groq": 0.45, "google_genai": 0.2, "openrouter": 0.3}
    )

    # Gemini 3 models think at length before answering unless told otherwise: about
    # 1,600 hidden tokens on one small turn, slow enough to hit the deadline below.
    # "low" answers in a second or two. Empty leaves the model's default.
    gemini_thinking: str = "low"

    # Seconds a call may take. Gemini turns this into a server-side deadline and
    # answers 504 DEADLINE_EXCEEDED when it runs out, so give it room.
    timeout: dict[str, float] = Field(
        default_factory=lambda: {"groq": 30.0, "google_genai": 90.0, "openrouter": 60.0}
    )

    # Tokens per minute per key, so calls are spaced before a provider says 429.
    # Groq free tier: about 8,000 per model per org. 0 means no pacing.
    tpm: dict[str, int] = Field(
        default_factory=lambda: {"groq": 8000, "google_genai": 200_000, "openrouter": 0}
    )

    # Simulation.
    seed: int = 214
    data_dir: Path = Path("runs")
    tokens_per_key_per_sol: int = 60_000

    _keys: dict[str, list[SecretStr]] = PrivateAttr(default_factory=dict)
    _env: dict[str, str] = PrivateAttr(default_factory=dict)

    def model_post_init(self, _context: object) -> None:
        env: dict[str, str] = {}
        if self.env_path and self.env_path.is_file():
            env.update({k: v for k, v in dotenv_values(self.env_path).items() if v})
        env.update(os.environ)
        self._env = env
        for provider, pattern in KEY_PATTERNS.items():
            seen: set[str] = set()
            pool: list[SecretStr] = []
            for name in sorted((n for n in env if pattern.match(n)), key=_natural):
                for value in env[name].split(","):
                    value = value.strip()
                    if value and value not in seen:
                        seen.add(value)
                        pool.append(SecretStr(value))
            self._keys[provider] = pool

    def keys(self, provider: str) -> list[SecretStr]:
        return list(self._keys.get(provider, []))

    def key_counts(self) -> dict[str, int]:
        return {p: len(v) for p, v in self._keys.items()}

    def available_providers(self) -> set[str]:
        return {p for p, v in self._keys.items() if v}

    @property
    def sol_token_budget(self) -> int:
        return self.tokens_per_key_per_sol * max(1, sum(self.key_counts().values()))

    def export_tracing(self) -> list[str]:
        """Copy LangSmith settings from the env file into the process so runs are traced."""
        exported = []
        for name, value in self._env.items():
            if TRACING_VARS.match(name) and name not in os.environ:
                os.environ[name] = value
                exported.append(name)
        return exported


@lru_cache
def get_settings() -> Settings:
    return Settings()
