"""Model routing across every key you have.

Each provider key belongs to its own organization or project with its own
quota, so every key gets its own client and its own rate limiter. A tier
(`fast` for adults, `small` for children, `deep` for reflection) is a pool of
members ordered by preferred provider, rotating through that provider's keys
call by call. A key that hits a rate limit cools down for as long as the
provider asks while the others carry the load; a daily limit or a bad key
parks it for much longer. Invalid structured output simply moves on to the
next member.
"""

from __future__ import annotations

import re
import threading
import time
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import Runnable
from pydantic import BaseModel, SecretStr

from ..config import Settings, get_settings

Tier = Literal["fast", "small", "deep"]
warnings.filterwarnings("ignore", message=".*fixed sampling defaults.*")
OPENROUTER_URL = "https://openrouter.ai/api/v1"
MIN_WAIT = 0.05  # seconds; when a key we woke for was taken, try again shortly
RESERVE_TOKENS = 2500  # expected size of one agent turn, reserved when a paced key is picked
SHORT = {"groq": "groq", "google_genai": "gemini", "openrouter": "openrouter"}

# How each provider is asked for a structured turn. gpt-oss on Groq sometimes names
# its tool call "functions.AgentTurn", which Groq rejects, so ask it for JSON that
# follows the schema instead of a tool call.
STRUCTURED_METHOD = {"groq": "json_schema"}


class NoModelAvailable(RuntimeError):
    pass


class PoolExhausted(RuntimeError):
    def __init__(self, errors: list[str]) -> None:
        super().__init__("every key failed: " + " | ".join(errors[-4:]))
        self.errors = errors


def build_model(
    provider: str, model: str, key: SecretStr, settings: Settings, limiter: InMemoryRateLimiter
) -> BaseChatModel:
    common: dict[str, Any] = {
        "temperature": settings.temperature,
        "rate_limiter": limiter,
        "max_retries": 1,  # the pool fails over faster than a client-side retry loop
        "timeout": settings.timeout.get(provider, 30.0),
    }
    secret = key.get_secret_value()
    if provider == "groq":
        return init_chat_model(model, model_provider="groq", api_key=secret, **common)
    if provider == "google_genai":
        if settings.gemini_thinking:
            common["thinking_level"] = settings.gemini_thinking
        return init_chat_model(
            model, model_provider="google_genai", google_api_key=secret, **common
        )
    if provider == "openrouter":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, base_url=OPENROUTER_URL, api_key=secret, **common)
    raise ValueError(f"unknown provider {provider!r}")


def cooldown_for(exc: Exception) -> float:
    """Seconds to rest a key after this error."""
    text = f"{type(exc).__name__} {exc}".lower()
    if any(s in text for s in ("401", "403", "invalid api key", "permission", "unauthorized")):
        return 6 * 3600
    if any(
        s in text
        for s in ("per day", "tokens per day", "requests per day", "(tpd)", "(rpd)", "daily")
    ):
        return 1800
    if any(
        s in text
        for s in ("429", "rate limit", "ratelimit", "resourceexhausted", "quota", "too many")
    ):
        m = re.search(r"(?:try again in|retry(?:[- ]after)?[: ]+)\s*([\d.]+)\s*(ms|s|m)?", text)
        if m:
            value, unit = float(m.group(1)), m.group(2) or "s"
            return max(2.0, value / 1000 if unit == "ms" else value * 60 if unit == "m" else value)
        return 30.0
    return 5.0


def describe_parse_error(err: Any) -> str:
    """Where a model's answer broke the schema and how, without the docs link.

    A pydantic message ends in a URL; the useful part ("intents.0.effect: Input
    tag 'construct' ...") is at the start.
    """
    for e in (err, getattr(err, "__cause__", None)):
        errors = getattr(e, "errors", None)
        if not callable(errors):
            continue
        try:
            items = errors()
        except Exception:
            continue
        if items:
            parts = [
                f"{'.'.join(str(x) for x in i.get('loc', ()))}: {i.get('msg', '')}"
                for i in items[:2]
            ]
            return "; ".join(parts)[:200]
    lines = [x.strip() for x in str(err).splitlines() if x.strip()]
    return " | ".join(x for x in lines if "errors.pydantic.dev" not in x)[:200]


@dataclass
class KeyState:
    """Shared by every chain that uses one key with one model."""

    tpm: float = 0.0  # tokens per minute this key may spend on the model; 0 means unpaced
    cool_until: float = 0.0


@dataclass
class Member:
    label: str
    provider: str
    runnable: Runnable
    state: KeyState = field(default_factory=KeyState)
    calls: int = 0
    failures: int = 0
    last_error: str = ""
    reserve: bool = False  # only used when no regular key can recover soon

    @property
    def cool_until(self) -> float:
        return self.state.cool_until

    @cool_until.setter
    def cool_until(self, value: float) -> None:
        self.state.cool_until = value


class Pool:
    """Rotate through keys within each provider group; skip keys that are resting.

    After each call a paced key rests long enough to stay under its tokens-per-
    minute quota, so the pool moves on to a fresh key instead of collecting 429s.
    If every key is resting, it waits (up to `max_wait` seconds) for the first one.
    """

    def __init__(
        self,
        groups: list[list[Member]],
        clock=time.monotonic,
        sleep=time.sleep,
        max_wait: float = 25.0,
        patience: float = 20.0,
    ) -> None:
        self.groups = [g for g in groups if g]
        self.clock, self.sleep, self.max_wait = clock, sleep, max_wait
        self.patience = patience
        self._turn = 0
        self._lock = threading.Lock()

    @property
    def members(self) -> list[Member]:
        return [m for g in self.groups for m in g]

    def order(self) -> list[Member]:
        """All members: preferred provider first, rotating through its keys."""
        with self._lock:
            n = self._turn
            self._turn += 1
        return [m for g in self.groups for m in (g[n % len(g) :] + g[: n % len(g)])]

    def _pick(self, desperate: bool = False) -> Member | None:
        """Choose a ready key and reserve it, so parallel agents never share a paced key."""
        order = self.order()
        with self._lock:
            now = self.clock()
            regular = [x for x in order if not x.reserve]
            m = next((x for x in regular if x.cool_until <= now), None)
            soonest = min((x.cool_until for x in regular), default=float("inf"))
            if m is None and (desperate or soonest - now > self.patience):
                m = next((x for x in order if x.reserve and x.cool_until <= now), None)
            if m is not None and m.state.tpm > 0:
                m.cool_until = now + RESERVE_TOKENS * 60 / m.state.tpm
            return m

    def _pace(self, m: Member, out: Any) -> None:
        """Replace the reservation with the real cost of the call."""
        if m.state.tpm <= 0:
            return
        raw = out.get("raw") if isinstance(out, dict) else out
        tokens = usage_tokens(raw) or RESERVE_TOKENS
        m.cool_until = self.clock() + tokens * 60 / m.state.tpm

    def invoke(self, payload: Any, config: Any = None) -> Any:
        errors: list[str] = []
        waited = 0.0
        failed = 0
        tries = 0
        # Only real attempts count against the limit. Waiting is bounded by max_wait:
        # with more agents than keys, another agent often takes the key we woke for,
        # and that should mean waiting a little longer, not giving up.
        while tries < 2 * len(self.members) + 4:
            m = self._pick(desperate=failed >= 2 or waited >= self.patience)
            if m is None:
                regular = [x.cool_until for x in self.members if not x.reserve]
                wait = min(regular or [x.cool_until for x in self.members]) - self.clock()
                wait = max(MIN_WAIT, wait)
                if waited + wait > self.max_wait:
                    errors.append(f"every key is resting for another {wait:.0f}s")
                    break
                self.sleep(wait)
                waited += wait
                continue
            tries += 1
            try:
                out = m.runnable.invoke(payload, config)
            except Exception as exc:
                m.failures += 1
                m.last_error = f"{type(exc).__name__}: {str(exc)[:160]}"
                m.cool_until = self.clock() + cooldown_for(exc)
                failed += 0 if m.reserve else 1
                errors.append(f"{m.label}: {m.last_error}")
                continue
            self._pace(m, out)
            if isinstance(out, dict):
                if out.get("parsed") is None and "parsing_error" in out:
                    m.failures += 1
                    m.last_error = f"unusable output: {describe_parse_error(out['parsing_error'])}"
                    m.cool_until = max(m.cool_until, self.clock() + 2)
                    errors.append(f"{m.label}: {m.last_error}")
                    continue
                out = {**out, "served_by": m.label}
            m.calls += 1
            return out
        raise PoolExhausted(errors)

    def stats(self) -> list[dict[str, Any]]:
        now = self.clock()
        return [
            {
                "key": m.label,
                "calls": m.calls,
                "failures": m.failures,
                "resting_s": max(0, round(m.cool_until - now)),
                "last_error": m.last_error,
            }
            for m in self.members
        ]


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
        self._limiters: dict[tuple[str, int], InMemoryRateLimiter] = {}
        self._models: dict[tuple[str, str, int], BaseChatModel] = {}
        self._states: dict[tuple[str, str, int], KeyState] = {}
        self._chains: dict[tuple[Tier, str], Any] = dict(chains or {})
        # Agents think in parallel, and on the first turn they all ask for the same
        # chain at once. Without this lock each could build its own pool, and calls
        # made through the copies that lose the race would vanish from the stats.
        self._lock = threading.RLock()

    def _limiter(self, provider: str, index: int) -> InMemoryRateLimiter:
        key = (provider, index)
        if key not in self._limiters:
            rps = self.settings.rps.get(provider, 0.3)
            self._limiters[key] = InMemoryRateLimiter(requests_per_second=rps, max_bucket_size=2)
        return self._limiters[key]

    def _model(self, provider: str, model: str, index: int, key: SecretStr) -> BaseChatModel:
        ident = (provider, model, index)
        if ident not in self._models:
            limiter = self._limiter(provider, index)
            self._models[ident] = build_model(provider, model, key, self.settings, limiter)
        return self._models[ident]

    def specs(self, tier: Tier) -> list[str]:
        s = self.settings
        first = {"fast": s.fast_model, "small": s.child_model, "deep": s.deep_model}[tier]
        return list(dict.fromkeys([first, s.fast_model, s.deep_model, s.fallback_model]))

    def available(self) -> bool:
        return bool(self.settings.available_providers())

    def chain(self, tier: Tier, schema: type[BaseModel] | None = None):
        name = schema.__name__ if schema else "text"
        with self._lock:
            if (tier, name) not in self._chains:
                self._chains[(tier, name)] = self._build(tier, schema)
            return self._chains[(tier, name)]

    def _build(self, tier: Tier, schema: type[BaseModel] | None) -> Pool:
        groups: list[list[Member]] = []
        for spec in self.specs(tier):
            provider, _, model = spec.partition(":")
            group = []
            for i, key in enumerate(self.settings.keys(provider)):
                m = self._model(provider, model, i, key)
                runnable = m
                if schema:
                    how = (
                        {"method": STRUCTURED_METHOD[provider]}
                        if provider in STRUCTURED_METHOD
                        else {}
                    )
                    runnable = m.with_structured_output(schema, include_raw=True, **how)
                label = f"{SHORT.get(provider, provider)}#{i + 1} {model}"
                state = self._states.setdefault(
                    (provider, model, i), KeyState(tpm=self.settings.tpm.get(provider, 0))
                )
                reserve = spec == self.settings.fallback_model and len(self.specs(tier)) > 1
                group.append(Member(label, provider, runnable, state=state, reserve=reserve))
            groups.append(group)
        pool = Pool(groups)
        if not pool.members:
            raise NoModelAvailable(
                "no provider key configured; set GROQ_API_KEY, GEMINI_API_KEY or OPENROUTER_API_KEY"
            )
        return pool

    def stats(self) -> dict[str, list[dict[str, Any]]]:
        return {
            f"{tier}/{name}": chain.stats()
            for (tier, name), chain in self._chains.items()
            if isinstance(chain, Pool)
        }


def usage_tokens(message: Any) -> int:
    meta = getattr(message, "usage_metadata", None) or {}
    return int(meta.get("total_tokens", 0))


def ping(settings: Settings | None = None) -> list[dict[str, Any]]:
    """One tiny live call per key, to check that every key and model works."""
    from langchain_core.messages import HumanMessage

    settings = settings or get_settings()
    preferred = {}
    for spec in (settings.fast_model, settings.deep_model, settings.fallback_model):
        provider, _, model = spec.partition(":")
        preferred.setdefault(provider, model)
    results = []
    for provider, keys in ((p, settings.keys(p)) for p in ("groq", "google_genai", "openrouter")):
        model = preferred.get(provider)
        for i, key in enumerate(keys):
            label = f"{SHORT[provider]}#{i + 1} {model}"
            if model is None:
                results.append({"key": label, "ok": False, "detail": "no model configured"})
                continue
            limiter = InMemoryRateLimiter(requests_per_second=5, max_bucket_size=5)
            start = time.perf_counter()
            try:
                msg = build_model(provider, model, key, settings, limiter).invoke(
                    [HumanMessage("Reply with exactly one word: ready")]
                )
                reply = str(msg.content).strip()[:40]
                ms = round((time.perf_counter() - start) * 1000)
                results.append({"key": label, "ok": True, "detail": f"{reply!r} in {ms} ms"})
            except Exception as exc:
                results.append(
                    {"key": label, "ok": False, "detail": f"{type(exc).__name__}: {str(exc)[:140]}"}
                )
    return results
