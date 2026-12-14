import pytest

from colony.engine import seed_world
from colony.engine.events import (
    Discovery,
    EventAdapter,
    ProposalMade,
    ProposalResolved,
    TimePassed,
    TrustChanged,
    VoteCast,
    apply,
)
from colony.engine.models import Proposal, RepairEffect
from colony.engine.physics import simulate


def test_apply_never_mutates_its_input():
    world = seed_world()
    after = apply(world, TimePassed(hours=1))
    assert world.hour == 15.6
    assert after.hour == pytest.approx(16.6)
    assert after.seq == world.seq + 1


def test_oxygen_falls_while_the_generator_is_broken():
    world, events = simulate(seed_world(), hours=12)
    assert world.resources.oxygen < seed_world().resources.oxygen
    assert any(e.type == "sol_started" for e in events)


def test_algae_discovery_slows_the_oxygen_decline():
    plain, _ = simulate(seed_world(), hours=10)
    with_algae = apply(seed_world(), Discovery(by="ilya", key="algae", title="Algae"))
    algae, _ = simulate(with_algae, hours=10)
    assert algae.resources.oxygen > plain.resources.oxygen


def test_an_approved_repair_restores_the_generator():
    world = seed_world()
    p = Proposal(
        id="p1",
        by="kai",
        title="Patch the seal",
        effect=RepairEffect(building="o2", worker="kai"),
        sol=world.sol,
    )
    world = apply(world, ProposalMade(proposal=p))
    for voter in ("ada", "kai", "mira"):
        world = apply(world, VoteCast(proposal="p1", voter=voter, yes=True))
    world = apply(world, ProposalResolved(proposal="p1", approved=True))
    assert world.buildings["o2"].repairing_by == "kai"

    world, events = simulate(world, hours=12)
    assert world.buildings["o2"].health == 100
    assert world.buildings["o2"].repairing_by is None
    assert any(e.type == "building_repaired" for e in events)


def test_trust_is_clamped():
    world = apply(seed_world(), TrustChanged(source="mira", target="kai", delta=0.5, reason="x"))
    assert world.colonists["mira"].trust["kai"] == 1.0


def test_a_healthy_colony_is_sustainable():
    world = seed_world()
    world.buildings["o2"].health = 100
    world, events = simulate(world, hours=24 * 10, step=2)
    assert all(c.alive for c in world.colonists.values())
    assert world.resources.oxygen > 50


def test_old_age_eventually_takes_the_founder():
    world = seed_world()
    world.buildings["o2"].health = 100
    world, events = simulate(world, hours=24 * 40, step=6)
    deaths = [e for e in events if e.type == "colonist_died"]
    assert any(e.colonist == "teo" and e.cause == "old age" for e in deaths)
    assert world.colonists["teo"].alive is False


def test_events_round_trip_through_json():
    e = ProposalResolved(proposal="p1", approved=True, sol=214, hour=16.0)
    assert EventAdapter.validate_json(EventAdapter.dump_json(e)) == e
