import pytest
from langchain_core.runnables import RunnableLambda

from colony.agents.llm import Member, Pool, PoolExhausted, Router, cooldown_for
from colony.config import Settings


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def ok(name):
    return RunnableLambda(lambda _x: {"raw": None, "parsed": name, "parsing_error": None})


def fail(message):
    def boom(_x):
        raise RuntimeError(message)

    return RunnableLambda(boom)


def member(label, runnable, provider="groq"):
    return Member(label=label, provider=provider, runnable=runnable)


def test_rotates_through_keys_of_the_preferred_provider_first():
    groq = [member(f"groq#{i}", ok(f"g{i}")) for i in (1, 2, 3)]
    gemini = [member("gemini#1", ok("m1"), "google_genai")]
    pool = Pool([groq, gemini], clock=Clock())
    served = [pool.invoke("hi")["served_by"] for _ in range(4)]
    assert served == ["groq#1", "groq#2", "groq#3", "groq#1"]


def test_rate_limited_key_rests_while_others_work():
    clock = Clock()
    flaky = member("groq#1", fail("Error code: 429 - Rate limit reached. Please try again in 7.5s"))
    steady = member("groq#2", ok("g2"))
    pool = Pool([[flaky, steady]], clock=clock)
    assert pool.invoke("hi")["served_by"] == "groq#2"
    assert flaky.cool_until == pytest.approx(clock.t + 7.5)
    assert all(pool.invoke("hi")["served_by"] == "groq#2" for _ in range(3))
    clock.t += 8
    flaky.runnable = ok("g1")
    assert {pool.invoke("hi")["served_by"] for _ in range(2)} == {"groq#1", "groq#2"}


def test_falls_through_providers_and_skips_unusable_output():
    bad_json = member(
        "groq#1", RunnableLambda(lambda _x: {"raw": None, "parsed": None, "parsing_error": "x"})
    )
    gemini = member("gemini#1", ok("m1"), "google_genai")
    pool = Pool([[bad_json], [gemini]], clock=Clock())
    assert pool.invoke("hi")["served_by"] == "gemini#1"


def test_exhausted_pool_reports_every_failure():
    clock = Clock()
    pool = Pool(
        [[member("groq#1", fail("boom")), member("groq#2", fail("boom"))]],
        clock=clock,
        sleep=clock.advance,
    )
    with pytest.raises(PoolExhausted) as err:
        pool.invoke("hi")
    assert len(err.value.errors) >= 2
    assert all(s["failures"] >= 1 for s in pool.stats())


def test_paced_keys_rest_by_tokens_and_the_pool_waits_when_all_rest():
    from langchain_core.messages import AIMessage

    from colony.agents.llm import KeyState

    def used(n):
        raw = AIMessage(
            content="", usage_metadata={"input_tokens": n, "output_tokens": 0, "total_tokens": n}
        )
        return RunnableLambda(lambda _x: {"raw": raw, "parsed": "ok", "parsing_error": None})

    clock = Clock()
    a = Member("groq#1", "groq", used(2000), state=KeyState(tpm=8000))
    b = Member("groq#2", "groq", used(2000), state=KeyState(tpm=8000))
    pool = Pool([[a, b]], clock=clock, sleep=clock.advance)
    assert pool.invoke("x")["served_by"] == "groq#1"
    assert a.cool_until == pytest.approx(clock.t + 15)  # 2000 tokens at 8000 per minute
    assert pool.invoke("x")["served_by"] == "groq#2"
    start = clock.t
    assert pool.invoke("x")["served_by"] in {"groq#1", "groq#2"}  # waited for a key to recover
    assert clock.t - start == pytest.approx(15)


def test_cooldowns_match_the_error():
    assert cooldown_for(RuntimeError("429 please try again in 450ms")) == 2.0
    assert cooldown_for(RuntimeError("Rate limit reached on tokens per day (TPD)")) == 1800
    assert cooldown_for(RuntimeError("Error code: 401 - Invalid API Key")) == 6 * 3600
    assert cooldown_for(RuntimeError("connection reset")) == 5.0


def test_router_builds_one_member_per_key(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "GROQ_API_KEY=g1\nGROQ_API_KEY_2=g2\nGROQ_API_KEY_3=g3\nGEMINI_API_KEY=m1\nGEMINI_API_KEY_2=m2\nOPENROUTER_API_KEY=o1\n"
    )
    router = Router(Settings(_env_file=None, env_path=env))
    fast = router.chain("fast")
    labels = [m.label.split()[0] for m in fast.members]
    assert labels == ["groq#1", "groq#2", "groq#3", "gemini#1", "gemini#2", "openrouter#1"]
    deep = router.chain("deep")
    assert deep.members[0].label.startswith("gemini#1")
    assert len({id(lim) for lim in router._limiters.values()}) == 6  # one limiter per key


def test_a_picked_paced_key_is_reserved_for_parallel_callers():
    from colony.agents.llm import KeyState

    clock = Clock()
    a = Member("groq#1", "groq", ok("a"), state=KeyState(tpm=8000))
    b = Member("groq#2", "groq", ok("b"), state=KeyState(tpm=8000))
    pool = Pool([[a, b]], clock=clock, sleep=clock.advance)
    first, second = pool._pick(), pool._pick()
    assert {first.label, second.label} == {"groq#1", "groq#2"}
    assert pool._pick() is None  # both reserved until their calls finish


def test_reserve_keys_wait_their_turn():
    clock = Clock()
    groq = member("groq#1", fail("429 rate limit. Please try again in 10s"))
    spare = Member("openrouter#1", "openrouter", ok("o"), reserve=True)
    pool = Pool([[groq], [spare]], clock=clock, sleep=clock.advance)
    groq_ok = ok("g")
    # Groq will be back in 10s, so the pool waits for it instead of spending the reserve.
    first = pool.invoke("x")
    assert first["served_by"] in {"openrouter#1", "groq#1"}
    groq.runnable = groq_ok
    assert pool.invoke("x")["served_by"] == "groq#1"
    assert spare.calls <= 1

    long = member("groq#2", fail("Rate limit reached on tokens per day (TPD)"))
    pool2 = Pool(
        [[long], [Member("openrouter#2", "openrouter", ok("o"), reserve=True)]],
        clock=clock,
        sleep=clock.advance,
    )
    assert pool2.invoke("x")["served_by"] == "openrouter#2"  # a daily limit is worth the reserve


def test_waiting_for_a_key_another_agent_took_does_not_use_up_tries():
    from colony.agents.llm import KeyState

    clock = Clock()
    key = Member("groq#1", "groq", ok("g"), state=KeyState(tpm=8000))
    key.cool_until = clock.t + 0.5
    taken = {"times": 15}

    def sleep(seconds):
        clock.advance(seconds)
        if taken["times"]:  # another agent grabbed the key just as it came back
            taken["times"] -= 1
            key.cool_until = clock.t + 0.5

    pool = Pool([[key]], clock=clock, sleep=sleep)
    assert pool.invoke("hi")["served_by"] == "groq#1"
    assert key.calls == 1 and key.failures == 0


def _router(tmp_path):
    env = tmp_path / ".env"
    env.write_text("GROQ_API_KEY=g1\nGROQ_API_KEY_2=g2\nGEMINI_API_KEY=m1\n")
    return Router(Settings(_env_file=None, env_path=env))


def test_parallel_agents_share_one_pool(tmp_path):
    import threading

    from colony.engine.intents import AgentTurn

    router = _router(tmp_path)
    start = threading.Barrier(8)
    pools = []

    def ask():
        start.wait()
        pools.append(router.chain("fast", AgentTurn))

    threads = [threading.Thread(target=ask) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len({id(p) for p in pools}) == 1  # every call lands in the stats


def test_each_provider_is_asked_the_way_it_answers_best(monkeypatch, tmp_path):
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_groq import ChatGroq

    from colony.engine.intents import AgentTurn

    methods = {}
    for cls in (ChatGroq, ChatGoogleGenerativeAI):
        original = cls.with_structured_output

        def spy(self, schema, *args, _original=original, _name=cls.__name__, **kwargs):
            methods[_name] = kwargs.get("method")
            return _original(self, schema, *args, **kwargs)

        monkeypatch.setattr(cls, "with_structured_output", spy)

    router = _router(tmp_path)
    router.chain("fast", AgentTurn)
    assert methods == {"ChatGroq": "json_schema", "ChatGoogleGenerativeAI": None}
    gemini = router._models[("google_genai", "gemini-3.5-flash-lite", 0)]
    assert gemini.thinking_level == "low" and gemini.timeout == 90
