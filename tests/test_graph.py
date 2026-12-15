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
    thoughts = [s.event for s in events if s.event.type == "thought"]
    assert all(t.ms is not None and t.ms >= 0 for t in thoughts)  # model calls are timed
    assert any(
        t.intents
        == [{"kind": "say", "channel": "council", "to": None, "text": "We fix the seal first."}]
        for t in thoughts
    )


def test_history_and_memory_survive_a_restart(tmp_path):
    db = tmp_path / "colony.db"
    first = open_season(db)
    list(first.run(sols=0.25))
    head = first.timeline.head

    again = open_season(db)
    assert again.timeline.head == head
    assert again.colony.memory.count("ada") == first.colony.memory.count("ada")


def test_every_turn_records_who_woke_and_why():
    from colony.narrate import line

    season = open_season()
    season.timeline.record(iv.whisper(season.timeline.head, "mira", "Kai is skimming power."))
    first = season.turn()
    decision = first[0].event
    assert decision.type == "woke"  # the routing decision opens every turn
    assert decision.awake[0] == "mira" and "a whisper" in decision.why["mira"]
    entry = line(season.timeline.head, first[0])
    assert entry["kind"] == "graph" and entry["text"].startswith("Awake: Mira (a whisper")

    events = list(season.run(sols=0.5))
    turns = [s.event for s in events if s.event.type == "woke"]
    ticks = [s for s in events if s.event.type == "time_passed"]
    assert len(turns) == len(ticks) == 12  # one routing decision per hour
    assert line(season.timeline.head, ticks[0])["kind"] == "tick"


def test_the_cap_leaves_a_waiting_list():
    from colony.agents.graph import woke

    world = seed_world()
    meteor = Stored(1, 214, 15.0, iv.meteor_shower(world))
    decision = woke(world, [meteor], turn=0, cap=2)
    assert len(decision.awake) == 2 and len(decision.skipped) == 3
    assert all("meteor shower" in decision.why[c] for c in decision.awake + decision.skipped)


def test_thoughts_carry_the_structured_output_and_timing():
    events = list(open_season().run(sols=0.25))
    thoughts = [s.event for s in events if s.event.type == "thought"]
    assert thoughts and all(t.ms is None for t in thoughts)  # instinct: nothing to time
    with_intents = [t for t in thoughts if t.intents]
    assert with_intents and all("kind" in i for t in with_intents for i in t.intents)
    votes = [s for s in events if s.event.type == "vote_cast"]
    if votes:
        from colony.narrate import line

        entry = line(open_season().timeline.head, votes[0])
        assert entry["kind"] == "vote" and " voted " in entry["text"]


def test_a_blocked_expedition_never_leaves():
    """The vote is re-checked inside the graph's act node, against the live world."""
    from colony.engine.events import ProposalMade, VoteCast
    from colony.engine.models import ExpeditionEffect, Proposal
    from colony.engine.rulebook import depart

    season = open_season()
    tl = season.timeline
    trip = ExpeditionEffect(destination="old_lander", members=["mira", "teo"])
    tl.record(ProposalMade(proposal=Proposal(id="p1", by="ada", title="Go", effect=trip, sol=214)))
    for c in tl.head.voters():
        tl.record(VoteCast(proposal="p1", voter=c.id, yes=True))
    # while the vote was open, someone else went out first
    tl.record(depart(tl.head, ExpeditionEffect(destination="ice_fields", members=["ilya"])))
    kinds = types(season.turn())
    resolved = [s.event for s in tl.events() if s.event.type == "proposal_resolved"]
    assert resolved[0].blocked == "an expedition is already out; wait for it to come back"
    assert "expedition_left" not in kinds
    assert [e.members for e in tl.head.expeditions.values()] == [["ilya"]]
    assert tl.head.colonists["mira"].present and tl.head.colonists["teo"].present
