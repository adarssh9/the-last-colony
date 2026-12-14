"""Model routing: which model thinks for whom, with fallbacks and a token budget.

Tiers map to models from settings: `fast` for adults' everyday turns, `small`
for children, `deep` for reflection. Each tier falls back through every other
configured provider, so one rate-limited key never stops the colony.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Literal

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from ..config import Settings, get_settings

Tier = Literal["fast", "small", "deep"]
OPENROUTER_URL = "https://openrouter.ai/api/v1"


class NoModelAvailable(RuntimeError):
    pass


def build_model(
    spec: str, settings: Settings, limiter: InMemoryRateLimiter
) -> BaseChatModel | None:
    """Build a chat model from '<provider>:<model id>', or None if there is no key."""
    provider, _, model = spec.partition(":")
    common: dict[str, Any] = {
        "temperature": settings.temperature,
        "rate_limiter": limiter,
        "max_retries": 2,
        "timeout": 45,
    }
    if provider == "groq" and settings.groq_api_key:
        key = settings.groq_api_key.get_secret_value()
        return init_chat_model(model, model_provider="groq", api_key=key, **common)
    if provider == "google_genai" and settings.google_api_key:
        key = settings.google_api_key.get_secret_value()
        return init_chat_model(model, model_provider="google_genai", google_api_key=key, **common)
    if provider == "openrouter" and settings.openrouter_api_key:
        from langchain_openai import ChatOpenAI

        key = settings.openrouter_api_key.get_secret_value()
        return ChatOpenAI(model=model, base_url=OPENROUTER_URL, api_key=key, **common)
    return None


class Budget:
    """Tokens per sol. When a sol's budget is spent, agents act on instinct."""

    def __init__(self, per_sol: int) -> None:
        self.per_sol = per_sol
        self.used: dict[int, int] = defaultdict(int)

    def allows(self, sol: int, estimate: int = 2500) -> bool:
        return self.used[sol] + estimate <= self.per_sol

    def spend(self, sol: int, tokens: int) -> None:
        self.used[sol] += tokens


class Router:
    def __init__(self, settings: Settings | None = None, chains: dict | None = None) -> None:
        self.settings = settings or get_settings()
        self._limiter = InMemoryRateLimiter(
            requests_per_second=self.settings.requests_per_second, max_bucket_size=2
        )
        self._models: dict[str, BaseChatModel] = {}
        self._chains: dict[tuple[Tier, str], Runnable] = dict(chains or {})

    def _model(self, spec: str) -> BaseChatModel | None:
        if spec not in self._models:
            m = build_model(spec, self.settings, self._limiter)
            if m is None:
                return None
            self._models[spec] = m
        return self._models[spec]

    def specs(self, tier: Tier) -> list[str]:
        s = self.settings
        first = {"fast": s.fast_model, "small": s.child_model, "deep": s.deep_model}[tier]
        order = [first, s.fast_model, s.deep_model, s.fallback_model]
        return list(dict.fromkeys(order))

    def available(self) -> bool:
        return bool(self.settings.available_providers())

    def chain(self, tier: Tier, schema: type[BaseModel] | None = None) -> Runnable:
        key = (tier, schema.__name__ if schema else "text")
        if key in self._chains:
            return self._chains[key]
        models = [m for m in (self._model(spec) for spec in self.specs(tier)) if m is not None]
        if not models:
            raise NoModelAvailable("no provider key configured; set GROQ_API_KEY or another key")
        if schema is not None:
            runnables = [m.with_structured_output(schema, include_raw=True) for m in models]
        else:
            runnables = list(models)
        chain = runnables[0].with_fallbacks(runnables[1:]) if len(runnables) > 1 else runnables[0]
        self._chains[key] = chain
        return chain


def usage_tokens(message: Any) -> int:
    meta = getattr(message, "usage_metadata", None) or {}
    return int(meta.get("total_tokens", 0))
