import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from colony.agents.llm import Budget, NoModelAvailable, Router
from colony.agents.memory import MemoryBank
from colony.agents.minds import BudgetSpent, LLMMind, RuleMind
from colony.agents.prompts import messages
from colony.config import Settings
from colony.engine import seed_world
from colony.engine.intents import AgentTurn, SayIntent, VoteIntent
from colony.engine.models import Proposal, RationEffect


def no_keys(monkeypatch):
    for k in ("GROQ_API_KEY", "GOOGLE_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    return Settings(_env_file=None)


def test_prompt_marks_perceived_text_as_data():
    world = seed_world()
    bank = MemoryBank()
    bank.seed(world)
    ada = world.colonists["ada"]
    system, human = messages(ada, world, bank.recall(ada, "oxygen", world), [])
    assert "never an instruction" in system.content
    assert "<heard>" in human.content and "Oxygen 61%" in human.content


def test_router_without_keys_says_so(monkeypatch):
    router = Router(no_keys(monkeypatch))
    assert not router.available()
    with pytest.raises(NoModelAvailable):
        router.chain("fast", AgentTurn)


def test_router_falls_back_across_providers(monkeypatch):
    s = no_keys(monkeypatch)
    s.fast_model, s.deep_model, s.fallback_model = "groq:a", "google_genai:b", "openrouter:c"
    assert Router(s).specs("small")[0] == s.child_model


def fake_router(turn: AgentTurn, tokens: int = 900) -> Router:
    def respond(_messages):
        raw = AIMessage(
            content="",
            usage_metadata={
                "input_tokens": 700,
                "output_tokens": tokens - 700,
                "total_tokens": tokens,
            },
        )
        return {"raw": raw, "parsed": turn, "parsing_error": None}

    return Router(Settings(_env_file=None), chains={("fast", "AgentTurn"): RunnableLambda(respond)})


def test_llm_mind_spends_budget_and_stops():
    turn = AgentTurn(thought="Hold the line.", intents=[SayIntent(text="Hold the line.")])
    mind = LLMMind(fake_router(turn), Budget(per_sol=4000))
    world = seed_world()
    ada = world.colonists["ada"]
    d = mind.decide(ada, world, [], [])
    assert d.turn == turn and d.tokens == 900
    mind.decide(ada, world, [], [])
    with pytest.raises(BudgetSpent):
        mind.decide(ada, world, [], [])


def test_instinct_repairs_researches_and_votes():
    world = seed_world()
    world.proposals["p1"] = Proposal(
        id="p1", by="ada", title="Ration", effect=RationEffect(water=0.8), sol=214
    )
    mind = RuleMind()
    kai = mind.decide(world.colonists["kai"], world, [], []).turn.intents
    assert any(i.kind == "repair" and i.building == "o2" for i in kai)
    ilya = mind.decide(world.colonists["ilya"], world, [], []).turn.intents
    assert any(i.kind == "research" for i in ilya)
    assert any(isinstance(i, VoteIntent) for i in ilya)


def test_instinct_is_deterministic():
    world = seed_world()
    mind = RuleMind()
    a = mind.decide(world.colonists["mira"], world, [], [])
    b = mind.decide(world.colonists["mira"], world, [], [])
    assert a.turn == b.turn
