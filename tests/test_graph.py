from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from colony.agents.graph import wake
from colony.agents.llm import Router
from colony.agents.minds import LLMMind
from colony.config import Settings
from colony.engine import interventions as iv
from colony.engine import seed_world
from colony.engine.chronicle import Stored
from colony.engine.intents import AgentTurn, SayIntent
from colony.season import open_season


def types(events):
    return [s.event.type for s in events]


def test_a_day_on_instinct_fixes_the_generator_and_finds_the_algae():
    season = open_season()
    events = list(season.run(sols=1))
    kinds = types(events)
    assert "thought" in kinds
    assert "repair_assigned" in kinds
    world = season.timeline.head
    assert "algae" in world.discoveries
    assert world.buildings["o2"].health == 100
    assert world.sol == 215


def test_runs_are_reproducible():
    a = [s.event for s in open_season().run(sols=0.5)]
    b = [s.event for s in open_season().run(sols=0.5)]
    assert a == b


def test_a_whisper_wakes_its_target_and_spreads_privately():
    season = open_season()
    season.timeline.record(iv.whisper(season.timeline.head, "mira", "Kai is skimming power."))
    first = season.turn()
    spoke = [s.event for s in first if s.event.type == "spoke"]
    assert any(e.speaker == "mira" and e.channel == "private" for e in spoke)
    mira = season.timeline.head.colonists["mira"]
    assert mira.trust["kai"] < 0.94


def test_wake_is_capped_and_prioritised():
    world = seed_world()
    whisper = Stored(1, 214, 15.0, iv.whisper(world, "teo", "hello"))
    awake = wake(world, [whisper], turn=0, cap=2)
    assert awake[0] == "teo" and len(awake) == 2


def test_the_graph_uses_the_model_and_falls_back_on_failure():
    calls = {"n": 0}

    def respond(_messages):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("429 rate limited")
        turn = AgentTurn(
            thought="Say it plainly.", intents=[SayIntent(text="We fix the seal first.")]
        )
        raw = AIMessage(
            content="", usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 800}
        )
        return {"raw": raw, "parsed": turn, "parsing_error": None}

    router = Router(
        Settings(_env_file=None), chains={("fast", "AgentTurn"): RunnableLambda(respond)}
    )
    season = open_season(mind=LLMMind(router))
    events = season.turn()
    spoken = [s.event.text for s in events if s.event.type == "spoke"]
    assert "We fix the seal first." in spoken
    assert calls["n"] >= 2  # the failed call fell back to instinct instead of stopping the turn


def test_history_and_memory_survive_a_restart(tmp_path):
    db = tmp_path / "colony.db"
    first = open_season(db)
    list(first.run(sols=0.25))
    head = first.timeline.head

    again = open_season(db)
    assert again.timeline.head == head
    assert again.colony.memory.count("ada") == first.colony.memory.count("ada")
