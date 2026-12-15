from colony.agents.minds import RuleMind
from colony.agents.prompts import briefing
from colony.engine import seed_world
from colony.engine.chronicle import Chronicle
from colony.engine.events import (
    EarthMessage,
    ExpeditionReturned,
    FellIll,
    Quarrel,
    TimePassed,
    apply,
)
from colony.engine.intents import (
    ProposeIntent,
    ReconcileIntent,
    TreatIntent,
    resolve,
)
from colony.engine.models import (
    BuildEffect,
    ExileEffect,
    ExpeditionEffect,
    PardonEffect,
    RuleEffect,
    WorldState,
)
from colony.engine.physics import simulate
from colony.engine.rulebook import depart, quarrel, stress_target
from colony.season import open_season


def fold(world, events):
    for e in events:
        world = apply(world, e)
    return world


def approve(world, effect, by="ada"):
    """Table and pass a proposal in one go, the way the council would."""
    from colony.engine.events import ProposalResolved

    (made,) = resolve(world, by, ProposeIntent(title="A proposal", effect=effect))
    assert made.type == "proposal_made", made
    world = apply(world, made)
    return apply(world, ProposalResolved(proposal=made.proposal.id, approved=True))


def test_old_chronicles_gain_the_new_plots():
    old = seed_world().model_dump(mode="json")
    for bid in ("battery", "recycler", "infirmary"):
        del old["buildings"][bid]
    del old["resources"]["materials"]
    world = WorldState.model_validate(old)
    assert not world.buildings["battery"].built and world.resources.materials == 25


def test_building_needs_know_how_materials_and_an_engineer():
    world = seed_world()
    build = ProposeIntent(title="Build it", effect=BuildEffect(building="battery", worker="kai"))
    assert "research battery_design" in resolve(world, "ada", build)[0].reason
    world.discoveries.append("battery_design")
    assert "needs 35 materials" in resolve(world, "ada", build)[0].reason
    world.resources.materials, world.resources.power = 50, 60
    world = approve(world, build.effect)
    assert world.resources.materials == 15 and world.resources.power == 50
    assert world.buildings["battery"].repairing_by == "kai"
    world, events = simulate(world, 30)
    assert any(e.type == "structure_completed" for e in events)
    assert world.built("battery")


def test_new_buildings_change_the_physics():
    def hour(world):
        world.hour = 2.0  # night, so the battery matters
        return apply(world, TimePassed(hours=1))

    base = hour(seed_world())
    with_battery = seed_world()
    with_battery.buildings["battery"].built, with_battery.buildings["battery"].health = True, 100
    assert hour(with_battery).resources.power > base.resources.power
    with_recycler = seed_world()
    with_recycler.buildings["recycler"].built, with_recycler.buildings["recycler"].health = (
        True,
        100,
    )
    assert hour(with_recycler).resources.water > base.resources.water


def test_expeditions_take_people_away_and_bring_things_back():
    world = seed_world()
    world.resources.materials = 10
    ridge_alone = ExpeditionEffect(destination="north_ridge", members=["kai"])
    refused = resolve(world, "ada", ProposeIntent(title="Go out", effect=ridge_alone))[0]
    assert refused.reason == "Rule 1: nobody walks the ridge alone"
    short_handed = world.model_copy(deep=True)
    short_handed.colonists["teo"].away = "exiled"
    too_many = ExpeditionEffect(destination="old_lander", members=["kai", "ilya", "mira"])
    asked = ProposeIntent(title="Go out", effect=too_many)
    assert "too few would be left" in resolve(short_handed, "ada", asked)[0].reason

    trip = ExpeditionEffect(destination="old_lander", members=["Kai", "Ilya"])
    world = approve(world, trip)
    left = depart(world, world.proposals[next(iter(world.proposals))].effect)
    assert left is not None and left == depart(
        world, trip.model_copy(update={"members": ["kai", "ilya"]})
    )
    world = apply(world, left)
    x = left.expedition
    assert world.colonists["kai"].away == x.id and "kai" not in {c.id for c in world.voters()}
    assert resolve(world, "kai", TreatIntent(patient="mira"))[0].reason == "away from the colony"
    world, events = simulate(world, x.back_at - world.clock + 0.5)
    back = [e for e in events if e.type == "expedition_returned"]
    assert len(back) == 1 and not world.expeditions
    assert world.colonists["kai"].away is None
    assert world.resources.materials > 10  # salvage, minus what the colony used meanwhile


def test_injuries_from_the_ridge_need_time_or_care():
    world = seed_world()
    trip = depart(world, ExpeditionEffect(destination="north_ridge", members=["kai", "ilya"]))
    trip.expedition.outcome.injuries = {"kai": 30.0}
    world = fold(world, [trip, ExpeditionReturned(expedition=trip.expedition)])
    kai = world.colonists["kai"]
    assert kai.ill == "injury" and kai.health == 70
    treated = resolve(world, "ilya", TreatIntent(patient="kai"))
    assert treated[0].type == "treated"
    assert apply(world, treated[0]).colonists["kai"].ill is None
    world.buildings["o2"].health = 100  # nobody is fixing the plant in this test
    healed, _ = simulate(world, 140)
    assert healed.colonists["kai"].ill is None  # an injury mends on its own, slowly


def test_a_fever_needs_someone_who_can_treat_it():
    world = apply(seed_world(), FellIll(colonist="mira"))
    assert world.colonists["mira"].ill == "fever"
    later, _ = simulate(world, 10)
    assert later.colonists["mira"].health < world.colonists["mira"].health
    assert "needs medicine" in resolve(world, "teo", TreatIntent(patient="mira"))[0].reason
    assert resolve(world, "ilya", TreatIntent(patient="mira"))[0].type == "treated"
    world.buildings["infirmary"].built, world.buildings["infirmary"].health = True, 100
    assert resolve(world, "teo", TreatIntent(patient="mira"))[0].type == "treated"
    assert (
        "fever|injury"
        in __import__("colony.engine.intents", fromlist=["RESEARCH"]).RESEARCH["field_medicine"][2]
    )


def test_rules_change_how_the_colony_lives():
    world = seed_world()
    rationed = approve(world, RuleEffect(rule="food_ration", on=True))
    assert rationed.rules == ["food_ration"]
    a = apply(world, TimePassed(hours=1))
    b = apply(rationed, TimePassed(hours=1))
    assert b.resources.food > a.resources.food
    assert stress_target(rationed, rationed.colonists["kai"]) > stress_target(
        world, world.colonists["kai"]
    )
    lifted = approve(rationed, RuleEffect(rule="food_ration", on=False))
    assert lifted.rules == []


def test_exile_and_pardon():
    world = seed_world()
    exile = ExileEffect(colonist="Kai")
    world = approve(world, exile)
    kai = world.colonists["kai"]
    assert kai.away == "exiled" and kai.alive and "kai" not in {c.id for c in world.present()}
    assert resolve(world, "kai", ReconcileIntent(other="ada"))[0].reason == "away from the colony"
    world = approve(world, PardonEffect(colonist="kai"))
    assert world.colonists["kai"].away is None


def test_strained_colonists_who_distrust_each_other_quarrel_and_can_make_peace():
    world = seed_world()
    world.planet.last_quarrel = None
    world.colonists["ada"].stress = 0.8
    world.colonists["ada"].trust["kai"] = 0.3
    fights = [quarrel(world.model_copy(update={"seq": s})) for s in range(60)]
    fight = next(f for f in fights if f)
    assert {fight.a, fight.b} == {"ada", "kai"}
    world = apply(world, fight)
    assert world.colonists["ada"].trust["kai"] < 0.3 and world.planet.last_quarrel is not None
    assert quarrel(world.model_copy(update={"seq": 999})) is None  # not again so soon
    made = resolve(world, "kai", ReconcileIntent(other="ada"))
    assert made[0].type == "reconciled"
    assert apply(world, made[0]).colonists["ada"].trust["kai"] > world.colonists["ada"].trust["kai"]
    calm = seed_world()
    calm.colonists["kai"].trust["mira"] = calm.colonists["mira"].trust["kai"] = 0.9
    assert "nothing to mend" in resolve(calm, "kai", ReconcileIntent(other="mira"))[0].reason


def test_a_passed_proposal_is_checked_again_when_the_vote_closes():
    """Season 5: two builds, each affordable when tabled, passed together and spent
    materials the colony did not have. The second one must be blocked instead."""
    from colony.agents.perception import perceive
    from colony.engine.chronicle import Stored
    from colony.engine.council import tally
    from colony.engine.events import VoteCast
    from colony.narrate import line

    world = seed_world()
    world.discoveries += ["battery_design", "field_medicine"]
    world.resources.materials, world.resources.power = 50, 80
    ids = []
    for bid in ("battery", "infirmary"):
        effect = BuildEffect(building=bid, worker="kai")
        (made,) = resolve(world, "ada", ProposeIntent(title=f"Build {bid}", effect=effect))
        assert made.type == "proposal_made", made  # each is affordable on its own
        world = apply(world, made)
        ids.append(made.proposal.id)
    for pid in ids:
        world = fold(world, [VoteCast(proposal=pid, voter=c.id, yes=True) for c in world.voters()])

    first = tally(world, ids[0])
    assert first.approved and first.blocked is None
    world = apply(world, first)
    assert world.resources.materials == 15

    second = tally(world, ids[1])
    assert second.approved
    assert second.blocked == "it needs 30 materials and the colony has 15"
    world = apply(world, second)
    assert world.proposals[ids[1]].status == "blocked"
    assert world.resources.materials == 15  # nothing was spent
    assert world.buildings["infirmary"].repairing_by is None
    assert world.colonists["ada"].stress == seed_world().colonists["ada"].stress

    stored = Stored(world.seq, world.sol, world.hour, second)
    entry = line(world, stored)
    assert entry["text"].startswith("Approved, 5 to 0, but it cannot go ahead: it needs 30")
    assert entry["blocked"] == second.blocked
    memories = {m.agent: m.text for m in perceive(world, stored)}
    assert "could not go ahead" in memories["mira"]


def test_an_expedition_whose_member_fell_ill_during_the_vote_is_blocked():
    from colony.engine.council import tally
    from colony.engine.events import VoteCast

    world = seed_world()
    effect = ExpeditionEffect(destination="old_lander", members=["mira", "teo"])
    (made,) = resolve(world, "ada", ProposeIntent(title="Salvage the lander", effect=effect))
    pid = made.proposal.id
    world = fold(world, [made, FellIll(colonist="mira")])
    world = fold(world, [VoteCast(proposal=pid, voter=c.id, yes=True) for c in world.voters()])
    result = tally(world, pid)
    assert result.approved and result.blocked == "mira is ill"
    world = apply(world, result)
    assert world.proposals[pid].status == "blocked" and not world.expeditions


def test_losing_a_vote_stings():
    from colony.engine.events import ProposalResolved, VoteCast

    world = seed_world()
    (made,) = resolve(
        world, "ada", ProposeIntent(title="A proposal", effect=RuleEffect(rule="food_ration"))
    )
    world = fold(world, [made, VoteCast(proposal=made.proposal.id, voter="kai", yes=False)])
    before = world.colonists["ada"]
    after = apply(world, ProposalResolved(proposal=made.proposal.id, approved=False))
    assert after.colonists["ada"].stress > before.stress
    assert after.colonists["ada"].trust["kai"] < before.trust["kai"]


def test_earth_remembers_whether_the_colony_answers():
    world = apply(seed_world(), EarthMessage(kind="order", sender="Mission control", text="Ice."))
    assert world.earth.order_since == world.clock
    ignored, events = simulate(world, 49)
    drop = [e for e in events if e.type == "earth_standing"]
    assert len(drop) == 1 and ignored.earth.standing < world.earth.standing
    from colony.engine.models import EarthReplyEffect

    answered = approve(world, EarthReplyEffect(order="ice", fraction=1.0))
    assert answered.earth.standing > world.earth.standing and answered.earth.order_since is None


def test_colonists_are_briefed_on_the_rulebook():
    world = seed_world()
    world.discoveries.append("battery_design")
    world.rules.append("double_shifts")
    world = apply(world, FellIll(colonist="mira"))
    text = briefing(world.colonists["kai"], world, [], [])
    for phrase in (
        "materials 25%",
        "Mission control's trust in the colony: 55/100",
        "Rules in force: double shifts",
        "Mira (mira) has a fever",
        "Who can treat: Ilya",
        "Can build battery (Battery bank",
        "Expedition destinations: ice_fields",
    ):
        assert phrase in text, phrase


def test_instinct_uses_the_new_rules_over_a_season():
    ch = Chronicle()
    ch.create("main", seed_world(7))
    season = open_season(chronicle=ch, timeline="main", mind=RuleMind(), checkpoints=False)
    kinds = {s.event.type for s in season.run(sols=12)}
    assert {"expedition_left", "expedition_returned", "structure_completed"} <= kinds
    world = season.timeline.head
    assert all(c.alive for c in world.colonists.values() if c.away != "exiled")
    assert ch.timeline("main").state_at(world.seq) == world
    quarrel_world = world.model_copy(deep=True)
    assert isinstance(quarrel_world, WorldState)


def test_quarrel_events_are_narrated_and_remembered():
    from colony.agents.perception import perceive
    from colony.engine.chronicle import Stored
    from colony.narrate import line

    world = seed_world()
    fight = Quarrel(a="ada", b="kai", about="rations")
    after = apply(world, fight)
    stored = Stored(after.seq, after.sol, after.hour, fight)
    assert line(after, stored)["text"] == "Ada and Kai argued about rations."
    memories = {m.agent: m.text for m in perceive(after, stored)}
    assert memories["ada"] == "I lost my temper with Kai about rations."
    assert memories["mira"] == "Ada and Kai argued about rations."
