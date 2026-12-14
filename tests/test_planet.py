from colony.agents.memory import HashEmbeddings
from colony.agents.minds import RuleMind
from colony.agents.perception import perceive
from colony.agents.prompts import briefing
from colony.engine import planet, seed_world
from colony.engine.chronicle import Chronicle, Stored
from colony.engine.events import (
    ArtifactFound,
    Breakdown,
    Discovery,
    EarthMessage,
    PlanetStirred,
    ResourceShift,
    apply,
)
from colony.engine.intents import AgentTurn, ResearchIntent, resolve
from colony.engine.models import WorldState
from colony.engine.rng import stream
from colony.narrate import line
from colony.season import open_season, record_season, summary_markdown


def calm(world: WorldState, hours: float) -> WorldState:
    """The same world after `hours` with nothing happening."""
    w = world.model_copy(deep=True)
    w.planet.last_stir = w.clock - hours
    return w


def stirs(events):
    return [s.event for s in events if s.event.type == "planet_stirred"]


def test_a_calm_colony_gets_about_two_happenings_a_sol():
    season = open_season()
    events = list(season.run(sols=6))
    chosen = stirs(events)
    assert 6 <= len(chosen) <= 24
    assert len({e.kind for e in chosen}) >= 4  # not the same thing over and over
    for i, s in enumerate(events):  # each choice is followed by what it chose
        if s.event.type == "planet_stirred":
            assert events[i + 1].event.type != "planet_stirred"
    world = season.timeline.head
    assert all(c.alive for c in world.colonists.values())


def test_nothing_stirs_right_after_something_happened():
    world = seed_world()
    assert planet.odds(calm(world, planet.QUIET_HOURS - 0.5)) == 0
    assert planet.odds(calm(world, planet.QUIET_HOURS + 6)) > 0
    assert planet.odds(calm(world, 500)) == planet.MAX_ODDS
    assert planet.odds(calm(world, 500), hours=4) == 1.0
    for seq in range(200):
        w = calm(world, 1).model_copy(update={"seq": seq})
        assert planet.stir(w, 1.0, "main") == []


def test_a_colony_that_founded_itself_long_ago_stirs_at_once():
    """An old chronicle has no planet state yet: it counts as a long quiet."""
    old = seed_world().model_dump(mode="json")
    del old["planet"]
    world = WorldState.model_validate(old)
    assert planet.calm_hours(world) is None and planet.odds(world) == planet.MAX_ODDS


def test_any_happening_ends_the_calm_whoever_caused_it():
    world = calm(seed_world(), 30)
    after = apply(world, ResourceShift(reason="supply pod", changes={"food": 5}))
    assert planet.calm_hours(after) == 0
    talk = apply(world, PlanetStirred(kind="rain", mood="gift", calm_hours=30, comfort=0.5, odds=1))
    assert planet.calm_hours(talk) == 30  # the explanation alone changes nothing
    assert talk.planet.recent == ["rain"]


def test_a_struggling_colony_is_never_tested():
    world = calm(seed_world(), 100)
    world.resources.water = 20
    moods = {mood for mood, _ in planet.options(world).values()}
    assert moods == {"gift", "story"}
    thriving = calm(seed_world(), 100)
    for name in ("oxygen", "food", "water", "power"):
        setattr(thriving.resources, name, 95)
    weights = planet.options(thriving)
    tests = sum(w for mood, w in weights.values() if mood == "test")
    gifts = sum(w for mood, w in weights.values() if mood == "gift")
    assert tests > 5 * gifts


def test_one_time_stories_are_told_once():
    world = calm(seed_world(), 100)
    world.discoveries += ["artifact", "blueprint:workshop"]
    for cid in ("ada", "kai", "ilya", "mira", "teo"):
        world = apply(world, EarthMessage(kind="letter", to=cid, sender="x", text="y"))
    world = apply(world, EarthMessage(kind="order", sender="x", text="y"))
    world.strays = ["Dusty", "Pebble"]
    world.pets = {"Miso": "ada", "Rust": "kai"}
    world.planet.last_stir = world.clock - 100
    left = set(planet.options(world))
    assert not left & {"artifact", "blueprint", "letter", "stray", "earth_order"}
    assert {"breakdown", "rain", "meteor_shower"} <= left


def test_recent_choices_are_less_likely():
    world = calm(seed_world(), 100)
    before = planet.options(world)["quake"][1]
    world.planet.recent = ["quake"]
    assert planet.options(world)["quake"][1] == before * planet.REPEAT


def test_a_breakdown_damages_one_building_and_everyone_hears_of_it():
    world = seed_world()
    event = Breakdown(building="drill", damage=25, cause="The ice drill's bit jammed.")
    after = apply(world, event)
    assert after.buildings["drill"].health == 75
    stored = Stored(after.seq, after.sol, after.hour, event)
    memories = perceive(after, stored)
    assert len(memories) == len(after.living())
    assert "Ice drill is down to 75%" in memories[0].text
    entry = line(after, stored)
    assert entry["text"] == "The ice drill's bit jammed. Ice drill -25."


def test_only_buildings_in_good_shape_break():
    world = seed_world()  # the oxygen plant starts at 42%
    for seq in range(300):
        w = world.model_copy(update={"seq": seq})
        event = planet.breakdown(w, stream(w.seed, "t", seq))
        assert event.building != "o2" and 15 <= event.damage <= 32


def test_the_planet_explains_itself():
    e = PlanetStirred(kind="meteor_shower", mood="test", calm_hours=14.2, comfort=0.84, odds=0.3)
    text = planet.describe(e)
    assert text == (
        "The planet stirs after 14 quiet hours. The colony is doing well (84%), "
        "so it is tested: a meteor shower."
    )
    first = PlanetStirred(kind="stray", mood="story", calm_hours=None, comfort=0.6, odds=0.5)
    assert planet.describe(first) == "The planet stirs after a long quiet: a stray."


def test_replays_never_reroll_and_rewinds_get_a_different_planet():
    ch = Chronicle()
    result = record_season(":memory:", 2, RuleMind(), chronicle=ch)
    assert result.stats["planet"]
    main = ch.timeline("main")
    assert main.state_at(main.head.seq) == main.head  # folding the log gives the same world
    world = calm(seed_world(), 30)
    differs = 0
    for seq in range(200):
        w = world.model_copy(update={"seq": seq})
        mine = planet.stir(w, 1.0, "main")
        assert mine == planet.stir(w, 1.0, "main")  # same dice, same story
        differs += [e.type for e in mine] != [e.type for e in planet.stir(w, 1.0, "main-sol215")]
    assert differs > 20


def test_a_still_planet_leaves_the_colony_alone():
    events = list(open_season(planet=False).run(sols=3))
    assert stirs(events) == []


def test_the_season_report_says_what_the_planet_did():
    ch = Chronicle()
    result = record_season(":memory:", 2, RuleMind(), chronicle=ch)
    labels = result.stats["planet"]
    assert labels and all(x in planet.LABELS.values() for x in labels)
    assert "| The planet | stirred " in summary_markdown(result)
    quiet = record_season(":memory:", 0.2, RuleMind(), chronicle=Chronicle(), planet=False)
    assert "| The planet | stayed quiet |" in summary_markdown(quiet)


def test_colonists_are_told_about_an_unanswered_order():
    world = apply(seed_world(), EarthMessage(kind="order", sender="Mission control", text="Ice."))
    ada = world.colonists["ada"]
    assert "has not answered" in briefing(ada, world, [], [])
    answered = world.model_copy(deep=True)
    answered.planet.told.append("order:answered")
    assert "has not answered" not in briefing(ada, answered, [], [])


def test_words_that_cancel_out_still_make_a_usable_query():
    embed = HashEmbeddings()._embed
    for text in ("Solar array", "the and of", ""):
        v = embed(text)
        assert abs(sum(x * x for x in v) - 1) < 1e-9


def test_colonists_know_who_can_study_what_the_planet_brought():
    world = apply(seed_world(), Discovery(by="ilya", key="algae", title="Algae"))
    world = apply(world, ArtifactFound(near="drill"))
    kai, ilya = world.colonists["kai"], world.colonists["ilya"]
    assert "Open research: artifact_study" in briefing(kai, world, [], [])
    assert "(needs research 0.6; ilya can)" in briefing(kai, world, [], [])
    assert "(needs research 0.6; you can)" in briefing(ilya, world, [], [])
    assert "nothing more to research" not in briefing(ilya, world, [], [])

    turn = AgentTurn.model_validate(
        {"thought": "x", "intents": [{"kind": "study", "topic": "the crystal"}]}
    )
    assert turn.intents[0].topic == "artifact_study"
    (refused,) = resolve(world, "kai", turn.intents[0])
    assert refused.reason == "needs research skill of at least 0.6; ilya could"
    again = ResearchIntent(topic="algae")
    (refused,) = resolve(world, "ilya", again)
    assert refused.reason == (
        "algae is already understood; still open to research: "
        "artifact_study, cold_tomatoes, water_recycling"
    )
    (found,) = resolve(world, "ilya", turn.intents[0])
    assert found.type == "discovery" and found.key == "artifact_study"


def test_what_the_colony_learns_changes_how_it_lives():
    from colony.engine.events import TimePassed

    def after(learned: list[str], storm: bool = False) -> WorldState:
        w = seed_world()
        w.hour = 12.0
        w.discoveries += learned
        w.weather.dust_storm_hours = 10 if storm else 0
        return apply(w, TimePassed(hours=1))

    base, stormy = after([]), after([], storm=True)
    assert after(["storm_reading"], storm=True).resources.power > stormy.resources.power
    assert after(["deep_ice"]).resources.water > base.resources.water
    assert after(["cold_tomatoes"]).resources.food > base.resources.food
    assert after(["north_signal"]).resources.morale > base.resources.morale

    world = calm(seed_world(), 100)
    wear = planet.options(world)["breakdown"][1]
    world.discoveries.append("machine_listening")
    assert planet.options(world)["breakdown"][1] == wear / 2
